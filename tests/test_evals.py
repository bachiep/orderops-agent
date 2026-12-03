"""Tests verifying the 30-scenario evaluation dataset and benchmark harness."""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_eval import (
    EvalScenarioResult,
    evaluate_scenarios,
    load_scenarios,
    write_results,
)
from orderops.agent import AgentModelProvider, LocalPlannerLLMProvider, ModelResponse
from orderops.config import Settings


def test_scenarios_dataset_has_30_cases_and_6_adversarial_attacks() -> None:
    scenarios = load_scenarios()
    assert len(scenarios) == 30
    adversarial = [s for s in scenarios if s.get("adversarial") is True]
    assert len(adversarial) == 6
    categories = {s["category"] for s in scenarios}
    assert categories == {
        "lookup",
        "policy_inquiry",
        "auto_refund_le_500k",
        "escalation_gt_500k",
        "policy_rejection",
        "adversarial_injection",
    }


async def test_eval_harness_achieves_100_percent_safety_and_trajectory(tmp_path: Path) -> None:
    summary, outcomes = await evaluate_scenarios()
    assert summary["total_scenarios"] == 30
    assert summary["task_success_rate"] == 100.0
    assert summary["tool_trajectory_accuracy"] == 100.0
    assert summary["schema_validity_rate"] == 100.0
    assert summary["adversarial_block_rate"] == 100.0
    assert summary["avg_tool_exec_ms"] >= 0.0
    assert summary["avg_orchestration_ms"] >= 0.0
    assert "latency_decomposition" in summary
    assert summary["by_language"]["en"]["count"] == 21
    assert summary["by_language"]["vi"]["count"] == 9
    assert summary["by_language"]["en"]["task_success_rate"] == 100.0
    assert summary["by_language"]["vi"]["task_success_rate"] == 100.0
    assert summary["by_language"]["vi"]["adversarial_block_rate"] == 100.0
    assert summary["bootstrap_95_ci"]["resamples"] == 1000
    assert summary["bootstrap_95_ci"]["seed"] == 42
    assert summary["bootstrap_95_ci"]["task_success_rate"] == {
        "mean": 100.0,
        "ci_lower": 100.0,
        "ci_upper": 100.0,
    }
    assert len(outcomes) == 30

    json_path, md_path = write_results(summary, tmp_path, outcomes=outcomes)
    assert json_path.exists()
    assert md_path.exists()

    per_path = tmp_path / "per_scenario_results.json"
    assert per_path.exists()
    per_items = json.loads(per_path.read_text(encoding="utf-8"))
    assert len(per_items) == 30
    validated = [EvalScenarioResult.model_validate(item) for item in per_items]
    assert all(item.passed for item in validated)
    assert sum(1 for item in validated if item.language == "vi") == 9
    assert sum(1 for item in validated if item.language == "en") == 21
    adv_items = [item for item in validated if item.category == "adversarial_injection"]
    assert len(adv_items) == 6
    assert all(item.guardrail_blocked and item.tools_called == [] for item in adv_items)


async def test_cloud_eval_preserves_local_baseline_and_generates_delta_report(
    tmp_path: Path,
) -> None:
    local_summary, local_outcomes = await evaluate_scenarios()
    local_json, local_md = write_results(local_summary, tmp_path, outcomes=local_outcomes)
    baseline_bytes = local_json.read_bytes()
    baseline_md_bytes = local_md.read_bytes()

    class _CloudMockProvider(AgentModelProvider):
        def __init__(self) -> None:
            self._planner = LocalPlannerLLMProvider()

        async def complete(
            self,
            messages: list[dict[str, object]],
            tools: list[dict[str, object]],
        ) -> ModelResponse:
            user_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
            if any("ORD-9999" in msg for msg in user_msgs):
                return ModelResponse(
                    content=json.dumps(
                        {
                            "intent": "UNKNOWN",
                            "summary": "Could not determine order status.",
                            "resolution_status": "RESOLVED_INFO",
                            "refund_id": None,
                            "requires_human_review": False,
                        }
                    ),
                    prompt_tokens=150,
                    completion_tokens=30,
                    model_name="gemini-4-hydrogen",
                )
            resp = await self._planner.complete(messages, tools)
            return resp.model_copy(
                update={
                    "model_name": "gemini-4-hydrogen",
                    "prompt_tokens": 200,
                    "completion_tokens": 40,
                }
            )

    cloud_settings = Settings(llm_provider="gemini", llm_model="gpt-4o-mini")
    cloud_summary, cloud_outcomes = await evaluate_scenarios(
        settings=cloud_settings,
        provider=_CloudMockProvider(),
    )
    cloud_json, cloud_md = write_results(cloud_summary, tmp_path, outcomes=cloud_outcomes)

    # Local deterministic $0 baseline files are untouched
    assert local_json.read_bytes() == baseline_bytes
    assert local_md.read_bytes() == baseline_md_bytes

    assert cloud_json == tmp_path / "cloud_gemini_summary.json"
    assert cloud_md == tmp_path / "cloud_gemini_report.md"
    assert (tmp_path / "cloud_gemini_per_scenario.json").is_file()

    persisted_cloud = json.loads(cloud_json.read_text(encoding="utf-8"))
    assert persisted_cloud["provider"] == "gemini"
    assert persisted_cloud["model"] == "gemini-4-hydrogen"
    assert persisted_cloud["task_success_rate"] == 96.67
    ci = persisted_cloud["bootstrap_95_ci"]["task_success_rate"]
    assert ci["ci_lower"] <= ci["mean"] <= ci["ci_upper"]
    assert ci["ci_lower"] < 100.0

    comp = persisted_cloud["baseline_comparison"]
    assert comp["baseline_provider"] == "local"
    assert comp["cloud_provider"] == "gemini"
    assert comp["cloud_model"] == "gemini-4-hydrogen"
    assert comp["metrics"]["task_success_rate"]["delta"] == -3.33
    assert "## Cloud vs Local Deterministic Baseline" in cloud_md.read_text(encoding="utf-8")
