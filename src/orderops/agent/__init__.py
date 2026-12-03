"""Bounded tool-calling agent orchestration and LLM provider adapters."""

from orderops.agent.providers import (
    GEMINI_API_REVISION,
    GEMINI_INTERACTIONS_URL,
    AgentModelProvider,
    GeminiProvider,
    LocalPlannerLLMProvider,
    ModelResponse,
    ModelToolCall,
    OpenAICompatibleProvider,
    ScriptedMockLLMProvider,
    build_model_provider,
)
from orderops.agent.runner import AgentRunner
from orderops.agent.schemas import (
    AgentRunRequest,
    AgentStreamEvent,
    IntentType,
    ResolutionStatus,
    TokenUsage,
    ToolTraceStep,
    TriageResolution,
)
from orderops.config import resolve_gemini_model

__all__ = [
    "AgentModelProvider",
    "AgentRunRequest",
    "AgentRunner",
    "AgentStreamEvent",
    "GEMINI_API_REVISION",
    "GEMINI_INTERACTIONS_URL",
    "GeminiProvider",
    "IntentType",
    "LocalPlannerLLMProvider",
    "ModelResponse",
    "ModelToolCall",
    "OpenAICompatibleProvider",
    "ResolutionStatus",
    "ScriptedMockLLMProvider",
    "TokenUsage",
    "ToolTraceStep",
    "TriageResolution",
    "build_model_provider",
    "resolve_gemini_model",
]
