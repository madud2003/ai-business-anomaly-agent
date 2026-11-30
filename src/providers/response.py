from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    latency: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentResult:
    content: str
    source: Literal["llm_generated", "deterministic_fallback"]
    status: Literal[
        "complete",
        "partial",
        "provider_unavailable",
        "provider_error",
    ]
    provider: str | None = None
    error_category: str | None = None