"""Groq adapter for Leo's provider-neutral inference contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any, Callable

from core.inference import (
    ChatMessage,
    DEFAULT_TIMEOUT_SECONDS,
    InferenceRequest,
    InferenceResponse,
    TokenUsage,
    ToolCall,
)
from core.inference_errors import (
    InferenceAuthenticationError,
    InferenceConnectionError,
    InferenceError,
    InferenceInvalidRequestError,
    InferenceRateLimitError,
    InferenceServiceError,
    InferenceTimeoutError,
)

GROQ_API_BASE_URL = "https://api.groq.com"


class GroqProvider:
    def __init__(
        self,
        model: str,
        api_key: str,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Groq model must be a non-empty string.")
        if not isinstance(api_key, str) or not api_key:
            raise ValueError("Groq API key must be a non-empty string.")
        if client_factory is None:
            from langchain_groq import ChatGroq

            client_factory = ChatGroq
        self._model_name = model
        self._api_key = api_key
        self._client_factory = client_factory
        try:
            self._client = self._client_factory(
                model=self._model_name,
                api_key=self._api_key,
                base_url=GROQ_API_BASE_URL,
                timeout=DEFAULT_TIMEOUT_SECONDS,
                max_retries=0,
            )
        except Exception as exc:
            raise _normalized_groq_error(exc) from None

    def invoke(self, request: InferenceRequest) -> InferenceResponse:
        timeout = _validated_timeout(request.timeout_seconds)
        messages = _convert_messages(request.messages)
        model = self._client
        try:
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
                max_tokens=request.max_output_tokens,
                timeout=timeout,
            )
        except InferenceError:
            raise
        except Exception as exc:
            raise _normalized_groq_error(exc) from None
        return _normalize_response(result, self._model_name)


def _validated_timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout_seconds must be a positive finite number")
    try:
        timeout = float(value)
    except (OverflowError, ValueError):
        raise ValueError(
            "timeout_seconds must be a positive finite number"
        ) from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds must be a positive finite number")
    return timeout


def _convert_messages(messages: Any) -> list[Any]:
    from langchain_core.messages import (
        AIMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )

    converted = []
    for message in messages:
        if message.role == "system":
            converted.append(SystemMessage(content=message.content))
        elif message.role == "user":
            converted.append(HumanMessage(content=message.content))
        elif message.role == "assistant":
            calls = [
                {
                    "name": call.name,
                    "args": dict(call.arguments),
                    "id": call.id,
                }
                for call in message.tool_calls
            ]
            converted.append(AIMessage(content=message.content, tool_calls=calls))
        elif message.role == "tool":
            kwargs = {
                "content": message.content,
                "tool_call_id": message.tool_call_id or "",
            }
            if message.name:
                kwargs["name"] = message.name
            converted.append(ToolMessage(**kwargs))
        else:
            raise ValueError(f"Unsupported chat message role: {message.role}")
    return converted


def _normalize_response(result: Any, configured_model: str) -> InferenceResponse:
    calls: list[ToolCall] = []
    invalid_calls: list[str] = []
    if getattr(result, "invalid_tool_calls", ()) or ():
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
            ToolCall(id=call_id, name=name, arguments=dict(arguments))
        )

    metadata = getattr(result, "response_metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    finish_reason = metadata.get("finish_reason", metadata.get("done_reason"))
    if not isinstance(finish_reason, str):
        finish_reason = None
    model = metadata.get("model_name", metadata.get("model", configured_model))
    if not isinstance(model, str) or not model:
        model = configured_model

    content = getattr(result, "content", "")
    if isinstance(content, list):
        content = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        )
    elif not isinstance(content, str):
        content = str(content or "")

    usage = _normalize_usage(getattr(result, "usage_metadata", None))
    if usage is None:
        usage = _normalize_usage(metadata.get("token_usage"), groq_names=True)

    return InferenceResponse(
        content=content,
        tool_calls=calls,
        provider="groq",
        model=model,
        finish_reason=finish_reason,
        usage=usage,
        invalid_tool_calls=invalid_calls,
    )


def _normalize_usage(
    value: Any, groq_names: bool = False
) -> TokenUsage | None:
    if not isinstance(value, Mapping):
        return None
    keys = (
        ("prompt_tokens", "completion_tokens", "total_tokens")
        if groq_names
        else ("input_tokens", "output_tokens", "total_tokens")
    )
    values = [value.get(key) for key in keys]
    if not any(type(item) is int for item in values):
        return None
    return TokenUsage(
        input_tokens=values[0] if type(values[0]) is int else None,
        output_tokens=values[1] if type(values[1]) is int else None,
        total_tokens=values[2] if type(values[2]) is int else None,
    )


def _normalized_groq_error(exc: Exception) -> InferenceError:
    from groq import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        AuthenticationError,
        BadRequestError,
        NotFoundError,
        PermissionDeniedError,
        RateLimitError,
        UnprocessableEntityError,
    )

    if isinstance(exc, APITimeoutError):
        return InferenceTimeoutError("groq", "Groq request timed out.")
    if isinstance(exc, APIConnectionError):
        return InferenceConnectionError(
            "groq", "Groq could not be reached over the network."
        )
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return InferenceAuthenticationError(
            "groq",
            "Groq rejected authentication or permission for this request.",
        )
    if isinstance(exc, RateLimitError) or (
        isinstance(exc, APIStatusError)
        and getattr(exc, "status_code", None) == 402
    ):
        return InferenceRateLimitError(
            "groq", "Groq rate limit or quota was reached."
        )
    if isinstance(
        exc, (BadRequestError, NotFoundError, UnprocessableEntityError)
    ):
        return InferenceInvalidRequestError(
            "groq", "Groq rejected the request or configured model."
        )
    if isinstance(exc, APIStatusError):
        return InferenceServiceError(
            "groq", "Groq service failed to process the request."
        )
    return InferenceServiceError("groq", "Groq request failed.")
