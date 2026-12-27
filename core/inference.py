"""Provider-neutral inference contracts used by Leo's graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Protocol, Sequence

DEFAULT_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: Sequence["ToolCall"] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    json_schema: Mapping[str, object]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, object]


@dataclass(frozen=True)
class InferenceRequest:
    messages: Sequence[ChatMessage]
    tools: Sequence[ToolDefinition] = ()
    temperature: float = 0.0
    max_output_tokens: int = 150
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class InferenceResponse:
    content: str
    tool_calls: Sequence[ToolCall] = ()
    provider: str = ""
    model: str = ""
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    invalid_tool_calls: Sequence[str] = ()


class InferenceProvider(Protocol):
    def invoke(self, request: InferenceRequest) -> InferenceResponse: ...
