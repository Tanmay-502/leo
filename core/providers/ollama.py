"""Ollama adapter for Leo's provider-neutral inference contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from threading import Lock
from typing import Any

from core.inference import (
    ChatMessage,
    DEFAULT_TIMEOUT_SECONDS,
    InferenceRequest,
    InferenceResponse,
    TokenUsage,
    ToolCall,
)


class OllamaProvider:
    def __init__(
        self,
        model: str,
        base_url: str,
        keep_alive: int | str,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if client_factory is None:
            from langchain_ollama import ChatOllama

            client_factory = ChatOllama
        self._model_name = model
        self._client_factory = client_factory
        self._client_args = {
            "model": model,
            "base_url": base_url,
            "keep_alive": keep_alive,
            "temperature": 0,
            "num_predict": 150,
        }
        self._clients: dict[float, Any] = {}
        self._clients_lock = Lock()
        self._client = self._create_client(DEFAULT_TIMEOUT_SECONDS)
        self._clients[DEFAULT_TIMEOUT_SECONDS] = self._client

    def _create_client(self, timeout_seconds: float) -> Any:
        return self._client_factory(
            **self._client_args,
            sync_client_kwargs={"timeout": timeout_seconds},
        )

    def _client_for_timeout(self, timeout_seconds: float) -> Any:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        try:
            key = float(timeout_seconds)
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                "timeout_seconds must be a positive finite number"
            ) from exc
        if not math.isfinite(key) or key <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")
        with self._clients_lock:
            if key not in self._clients:
                self._clients[key] = self._create_client(key)
            return self._clients[key]

    def invoke(self, request: InferenceRequest) -> InferenceResponse:
        from langchain_core.messages import (
            AIMessage,
            HumanMessage,
            SystemMessage,
            ToolMessage,
        )

        messages = []
        for message in request.messages:
            if message.role == "system":
                messages.append(SystemMessage(content=message.content))
            elif message.role == "user":
                messages.append(HumanMessage(content=message.content))
            elif message.role == "assistant":
                calls = [
                    {
                        "name": call.name,
                        "args": dict(call.arguments),
                        "id": call.id,
                    }
                    for call in message.tool_calls
                ]
                messages.append(AIMessage(content=message.content, tool_calls=calls))
            elif message.role == "tool":
                kwargs = {
                    "content": message.content,
                    "tool_call_id": message.tool_call_id or "",
                }
                if message.name:
                    kwargs["name"] = message.name
                messages.append(ToolMessage(**kwargs))
            else:
                raise ValueError(f"Unsupported chat message role: {message.role}")

        model = self._client_for_timeout(request.timeout_seconds)
        if request.tools:
            model = model.bind_tools(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": definition.name,
                            "description": definition.description,
                            "parameters": dict(definition.json_schema),
                        },
                    }
                    for definition in request.tools
                ]
            )

        result = model.invoke(
            messages,
            temperature=request.temperature,
            num_predict=request.max_output_tokens,
        )
        return self._normalize_response(result)

    def _normalize_response(self, result: Any) -> InferenceResponse:
        calls: list[ToolCall] = []
        invalid_calls: list[str] = []
        native_invalid = getattr(result, "invalid_tool_calls", ()) or ()
        if native_invalid:
            invalid_calls.append("malformed structured tool call")

        raw_calls = getattr(result, "tool_calls", ()) or ()
        if not isinstance(raw_calls, (list, tuple)):
            invalid_calls.append("malformed structured tool call")
            raw_calls = ()

        for call in raw_calls:
            if not isinstance(call, Mapping):
                invalid_calls.append("malformed structured tool call")
                continue
            name = call.get("name")
            call_id = call.get("id")
            arguments = call.get("args")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    arguments = None
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(call_id, str)
                or not call_id
                or not isinstance(arguments, Mapping)
            ):
                invalid_calls.append("malformed structured tool call")
                continue
            calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments=dict(arguments),
                )
            )

        metadata = getattr(result, "response_metadata", {}) or {}
        finish_reason = None
        if isinstance(metadata, Mapping):
            candidate = metadata.get("finish_reason", metadata.get("done_reason"))
            if isinstance(candidate, str):
                finish_reason = candidate

        raw_usage = getattr(result, "usage_metadata", None)
        usage = None
        if isinstance(raw_usage, Mapping):
            usage_values = {
                key: raw_usage.get(key)
                for key in ("input_tokens", "output_tokens", "total_tokens")
            }
            if any(type(value) is int for value in usage_values.values()):
                usage = TokenUsage(
                    input_tokens=usage_values["input_tokens"]
                    if type(usage_values["input_tokens"]) is int
                    else None,
                    output_tokens=usage_values["output_tokens"]
                    if type(usage_values["output_tokens"]) is int
                    else None,
                    total_tokens=usage_values["total_tokens"]
                    if type(usage_values["total_tokens"]) is int
                    else None,
                )

        content = getattr(result, "content", "")
        if not isinstance(content, str):
            content = str(content or "")
        return InferenceResponse(
            content=content,
            tool_calls=calls,
            provider="ollama",
            model=self._model_name,
            finish_reason=finish_reason,
            usage=usage,
            invalid_tool_calls=invalid_calls,
        )
