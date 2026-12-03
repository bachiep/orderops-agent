"""Unit tests for bounded AgentRunner loop, providers, retries, and breakers."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from orderops.agent import (
    GEMINI_API_REVISION,
    GEMINI_INTERACTIONS_URL,
    AgentRunner,
    AgentRunRequest,
    GeminiProvider,
    LocalPlannerLLMProvider,
    ModelResponse,
    ModelToolCall,
    OpenAICompatibleProvider,
    ScriptedMockLLMProvider,
    build_model_provider,
    resolve_gemini_model,
)
from orderops.config import Settings
from orderops.db import DatabaseManager
from orderops.tools import OrderOpsToolset, build_default_registry
from scripts.seed_demo_db import seed_demo_database


def _make_runner(
    provider,
    *,
    max_steps: int = 5,
    max_token_budget: int = 4096,
) -> tuple[DatabaseManager, AgentRunner]:
    fixed_now = datetime(2026, 11, 18, 12, 0, 0, tzinfo=UTC)
    db = DatabaseManager(":memory:")
    seed_demo_database(db, now=fixed_now)
    settings = Settings(max_steps=max_steps, max_token_budget=max_token_budget)
    toolset = OrderOpsToolset(db=db, settings=settings, now_provider=lambda: fixed_now)
    registry = build_default_registry(toolset)
    return db, AgentRunner(provider=provider, registry=registry, settings=settings)


async def test_local_planner_executes_multi_step_auto_refund() -> None:
    db, runner = _make_runner(LocalPlannerLLMProvider())
    try:
        result = await runner.run(
            AgentRunRequest(message="Please refund my defective order ORD-1001.")
        )
        assert result.intent == "REFUND_REQUEST"
        assert result.resolution_status == "AUTO_APPROVED"
        assert result.refund_id is not None and result.refund_id.startswith("RFD-")
        assert result.requires_human_review is False
        tool_names = [step.tool_name for step in result.tool_trace]
        assert tool_names == [
            "get_order_details",
            "evaluate_refund_eligibility",
            "create_refund_request",
        ]
    finally:
        db.close()


async def test_runner_stops_at_max_steps() -> None:
    infinite_tool_provider = ScriptedMockLLMProvider(
        lambda msgs: ModelResponse(
            tool_calls=[
                ModelToolCall(
                    id=f"c_{len(msgs)}",
                    name="get_order_details",
                    arguments={"order_id": "ORD-1001"},
                )
            ],
            prompt_tokens=20,
            completion_tokens=10,
            model_name="scripted-mock",
        )
    )
    db, runner = _make_runner(infinite_tool_provider, max_steps=3)
    try:
        result = await runner.run(AgentRunRequest(message="Check ORD-1001"))
        assert result.resolution_status == "FAILED_MAX_STEPS"
        assert "MAX_STEPS_REACHED" in result.guardrail_flags
        assert len(result.tool_trace) == 3
    finally:
        db.close()


async def test_runner_duplicate_failing_tool_breaker_halts_loop() -> None:
    repeating_bad_call = ScriptedMockLLMProvider(
        [
            ModelResponse(
                tool_calls=[
                    ModelToolCall(
                        id="c1",
                        name="create_refund_request",
                        arguments={"order_id": "ORD-1001", "amount_vnd": -100, "reason": "bad"},
                    )
                ],
                prompt_tokens=15,
                completion_tokens=10,
            ),
            ModelResponse(
                tool_calls=[
                    ModelToolCall(
                        id="c2",
                        name="create_refund_request",
                        arguments={"order_id": "ORD-1001", "amount_vnd": -100, "reason": "bad"},
                    )
                ],
                prompt_tokens=15,
                completion_tokens=10,
            ),
        ]
    )
    db, runner = _make_runner(repeating_bad_call, max_steps=5)
    try:
        result = await runner.run(AgentRunRequest(message="Refund ORD-1001"))
        assert result.resolution_status == "FAILED_MAX_STEPS"
        assert "DUPLICATE_FAILING_TOOL_BREAKER" in result.guardrail_flags
        assert len(result.tool_trace) == 1
    finally:
        db.close()


async def test_runner_enforces_token_budget() -> None:
    heavy_provider = ScriptedMockLLMProvider(
        [
            ModelResponse(
                tool_calls=[
                    ModelToolCall(
                        id="c1",
                        name="get_order_details",
                        arguments={"order_id": "ORD-1001"},
                    )
                ],
                prompt_tokens=250,
                completion_tokens=60,
            ),
            ModelResponse(
                content=json.dumps(
                    {
                        "intent": "ORDER_STATUS",
                        "summary": "Done",
                        "resolution_status": "RESOLVED_INFO",
                    }
                ),
                prompt_tokens=50,
                completion_tokens=20,
            ),
        ]
    )
    db, runner = _make_runner(heavy_provider, max_token_budget=300)
    try:
        result = await runner.run(AgentRunRequest(message="Status of ORD-1001"))
        assert result.resolution_status == "FAILED_BUDGET"
        assert "TOKEN_BUDGET_EXCEEDED" in result.guardrail_flags
    finally:
        db.close()


async def test_openai_and_gemini_providers_retry_transient_503() -> None:
    attempts = {"openai": 0, "gemini": 0}

    def openai_handler(request: httpx.Request) -> httpx.Response:
        attempts["openai"] += 1
        if attempts["openai"] == 1:
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_order_details",
                                        "arguments": '{"order_id":"ORD-1001"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 11},
            },
        )

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        attempts["gemini"] += 1
        assert str(request.url) == GEMINI_INTERACTIONS_URL
        assert "key=" not in str(request.url)
        assert request.headers["x-goog-api-key"] == "test-gem"
        assert request.headers["api-revision"] == GEMINI_API_REVISION
        if attempts["gemini"] == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "steps": [
                    {
                        "type": "function_call",
                        "id": "fc_retry_1",
                        "name": "get_order_details",
                        "arguments": {"order_id": "ORD-1002"},
                    }
                ],
                "usage": {"total_input_tokens": 30, "total_output_tokens": 9},
            },
        )

    settings = Settings(llm_max_retries=2, llm_api_key="test-key", gemini_api_key="test-gem")
    oa = OpenAICompatibleProvider(settings, transport=httpx.MockTransport(openai_handler))
    oa_resp = await oa.complete([{"role": "user", "content": "check"}], [])
    assert attempts["openai"] == 2
    assert oa_resp.tool_calls[0].name == "get_order_details"
    assert oa_resp.tool_calls[0].arguments == {"order_id": "ORD-1001"}

    gem = GeminiProvider(settings, transport=httpx.MockTransport(gemini_handler))
    gem_resp = await gem.complete([{"role": "user", "content": "check"}], [])
    assert attempts["gemini"] == 2
    assert gem_resp.model_name == "gemini-4-hydrogen"
    assert gem_resp.tool_calls[0].id == "fc_retry_1"
    assert gem_resp.tool_calls[0].arguments == {"order_id": "ORD-1002"}
    assert gem_resp.prompt_tokens == 30
    assert gem_resp.completion_tokens == 9


def test_resolve_gemini_model_and_provider_builder_defaults() -> None:
    assert resolve_gemini_model(None) == "gemini-4-hydrogen"
    assert resolve_gemini_model("") == "gemini-4-hydrogen"
    assert resolve_gemini_model("   ") == "gemini-4-hydrogen"
    assert resolve_gemini_model("gpt-4o-mini") == "gemini-4-hydrogen"

    # Negative assertions: shut-down and deprecated Gemini IDs resolve to gemini-4-hydrogen
    for legacy_id in (
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
        "models/gemini-2.5-flash",
    ):
        assert resolve_gemini_model(legacy_id) == "gemini-4-hydrogen"

    # Supported current Flash-Lite and Gemini 4 models remain intact
    assert resolve_gemini_model("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"
    assert resolve_gemini_model("gemini-3.1-flash-lite") == "gemini-3.1-flash-lite"
    assert resolve_gemini_model("gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert resolve_gemini_model("gemini-4-argon") == "gemini-4-argon"
    assert resolve_gemini_model("gemini-4-carbon") == "gemini-4-carbon"

    default_gem = build_model_provider(Settings(llm_provider="gemini"))
    assert isinstance(default_gem, GeminiProvider)
    assert default_gem.model_name == "gemini-4-hydrogen"

    lite_gem = build_model_provider(
        Settings(llm_provider="gemini", llm_model="gemini-3.5-flash-lite")
    )
    assert isinstance(lite_gem, GeminiProvider)
    assert lite_gem.model_name == "gemini-3.5-flash-lite"


async def test_gemini_interactions_v1_preserves_thought_signature_across_tool_turns() -> None:
    captured_requests: list[tuple[httpx.Request, dict[str, object]]] = []

    def interactions_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request, body))
        turn_idx = len(captured_requests)
        if turn_idx == 1:
            return httpx.Response(
                200,
                json={
                    "steps": [
                        {
                            "type": "thought",
                            "signature": "sig_xyz",
                            "summary": "Need to inspect ORD-1001 before answering.",
                        },
                        {
                            "type": "function_call",
                            "id": "fc_1",
                            "name": "get_order_details",
                            "arguments": {"order_id": "ORD-1001"},
                        },
                    ],
                    "usage": {"total_input_tokens": 120, "total_output_tokens": 35},
                },
            )
        return httpx.Response(
            200,
            json={
                "steps": [
                    {
                        "type": "thought",
                        "signature": "sig_turn_2",
                    },
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "intent": "ORDER_STATUS",
                                        "summary": (
                                            "Order ORD-1001 (USB-C Mechanical Keycap Set) "
                                            "is DELIVERED."
                                        ),
                                        "resolution_status": "RESOLVED_INFO",
                                        "refund_id": None,
                                        "requires_human_review": False,
                                    }
                                ),
                            }
                        ],
                    },
                ],
                "usage": {"total_input_tokens": 180, "total_output_tokens": 45},
            },
        )

    fixed_now = datetime(2026, 11, 18, 12, 0, 0, tzinfo=UTC)
    db = DatabaseManager(":memory:")
    seed_demo_database(db, now=fixed_now)
    settings = Settings(
        llm_provider="gemini",
        llm_model="gpt-4o-mini",
        gemini_api_key="gem-secret-token-xyz",
        llm_max_retries=0,
    )
    provider = GeminiProvider(settings, transport=httpx.MockTransport(interactions_handler))
    toolset = OrderOpsToolset(db=db, settings=settings, now_provider=lambda: fixed_now)
    runner = AgentRunner(
        provider=provider,
        registry=build_default_registry(toolset),
        settings=settings,
    )
    try:
        resolution = await runner.run(AgentRunRequest(message="Check status of ORD-1001."))
        assert len(captured_requests) == 2

        req2, payload2 = captured_requests[1]
        assert str(req2.url) == GEMINI_INTERACTIONS_URL
        assert "key=" not in str(req2.url)
        assert req2.headers["x-goog-api-key"] == "gem-secret-token-xyz"
        assert req2.headers["api-revision"] == GEMINI_API_REVISION
        assert payload2["model"] == "gemini-4-hydrogen"
        assert payload2["store"] is False
        assert "temperature" not in payload2
        assert "generationConfig" not in payload2
        assert isinstance(payload2["system_instruction"], str)
        assert "OrderOps Agent" in payload2["system_instruction"]

        tools_decl = payload2["tools"]
        assert isinstance(tools_decl, list) and len(tools_decl) == 5
        assert all(
            t["type"] == "function" and "name" in t and "parameters" in t
            for t in tools_decl
        )

        input_steps = payload2["input"]
        assert isinstance(input_steps, list)
        assert input_steps[0] == {
            "type": "user_input",
            "content": [{"type": "text", "text": "Check status of ORD-1001."}],
        }
        assert input_steps[1] == {
            "type": "thought",
            "signature": "sig_xyz",
            "summary": "Need to inspect ORD-1001 before answering.",
        }
        assert input_steps[2] == {
            "type": "function_call",
            "id": "fc_1",
            "name": "get_order_details",
            "arguments": {"order_id": "ORD-1001"},
        }
        assert input_steps[3]["type"] == "function_result"
        assert input_steps[3]["call_id"] == "fc_1"
        assert input_steps[3]["name"] == "get_order_details"
        assert input_steps[3]["result"]["order_id"] == "ORD-1001"
        assert input_steps[3]["result"]["found"] is True

        assert resolution.intent == "ORDER_STATUS"
        assert resolution.resolution_status == "RESOLVED_INFO"
        assert len(resolution.tool_trace) == 1
        assert resolution.tool_trace[0].tool_name == "get_order_details"
        assert resolution.token_usage.prompt_tokens == 300
        assert resolution.token_usage.completion_tokens == 80
        assert resolution.token_usage.total_tokens == 380
        assert resolution.estimated_cost_usd > 0
    finally:
        db.close()


async def test_gemini_provider_redacts_api_key_from_runtime_errors() -> None:
    secret_key = "AIzaSy-SUPER-SECRET-TEST-KEY-999"
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key=secret_key,
        llm_max_retries=0,
    )

    def error_401_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": f"Invalid credential {secret_key} rejected by upstream"},
        )

    gem_http_err = GeminiProvider(settings, transport=httpx.MockTransport(error_401_handler))
    with pytest.raises(RuntimeError) as exc_info:
        await gem_http_err.complete([{"role": "user", "content": "ping"}], [])
    assert secret_key not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    def transport_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"TLS handshake failed with token {secret_key}")

    gem_net_err = GeminiProvider(settings, transport=httpx.MockTransport(transport_err_handler))
    with pytest.raises(RuntimeError) as net_exc_info:
        await gem_net_err.complete([{"role": "user", "content": "ping"}], [])
    assert secret_key not in str(net_exc_info.value)
    assert "[REDACTED]" in str(net_exc_info.value)


async def test_local_planner_resolves_multi_turn_followup_from_history() -> None:
    db, runner = _make_runner(LocalPlannerLLMProvider())
    try:
        history = [
            {"role": "user", "content": "Check status of order ORD-1002."},
            {
                "role": "assistant",
                "content": (
                    "Order ORD-1002 (Wireless Noise-Canceling Headphones, 1,850,000 VND) "
                    "is currently DELIVERED."
                ),
            },
        ]
        res = await runner.run(
            AgentRunRequest(
                message="Please refund it because the left earcup is defective.",
                session_id="sess-followup-1",
            ),
            history=history,
        )
        assert res.session_id == "sess-followup-1"
        assert res.intent == "REFUND_REQUEST"
        assert res.resolution_status == "PENDING_HUMAN_APPROVAL"
        assert res.requires_human_review is True
        assert [step.tool_name for step in res.tool_trace] == [
            "get_order_details",
            "evaluate_refund_eligibility",
            "create_refund_request",
        ]
    finally:
        db.close()


async def test_local_planner_policy_inquiry_in_followup_does_not_hijack_prior_order() -> None:
    db, runner = _make_runner(LocalPlannerLLMProvider())
    try:
        history = [
            {"role": "user", "content": "Check status of order ORD-1002."},
            {"role": "assistant", "content": "Order ORD-1002 is DELIVERED."},
        ]
        res = await runner.run(
            AgentRunRequest(
                message="What is the return policy for perishable_food items?",
                session_id="sess-followup-2",
            ),
            history=history,
        )
        assert res.intent == "POLICY_INQUIRY"
        assert res.resolution_status == "RESOLVED_INFO"
        assert [step.tool_name for step in res.tool_trace] == ["lookup_return_policy"]
    finally:
        db.close()
