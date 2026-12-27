from types import SimpleNamespace

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.inference import ChatMessage, InferenceRequest, ToolCall, ToolDefinition
from core.inference_errors import (
    InferenceAuthenticationError,
    InferenceConnectionError,
    InferenceInvalidRequestError,
    InferenceRateLimitError,
    InferenceServiceError,
    InferenceTimeoutError,
)
from core.providers.groq import GroqProvider
from core.providers.groq import GROQ_API_BASE_URL


class FakeBoundRunnable:
    def __init__(self, client, tools):
        self.client = client
        self.tools = tools

    def invoke(self, messages, **kwargs):
        self.client.bound_invocations.append(
            {"tools": self.tools, "messages": messages, "kwargs": kwargs}
        )
        return self.client.invoke(messages, **kwargs)


class FakeChatGroq:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.invocations = []
        self.bound_invocations = []
        self.results = []
        self.bound_tools = None
        self.bind_count = 0

    def bind_tools(self, tools):
        self.bound_tools = tools
        self.bind_count += 1
        return FakeBoundRunnable(self, tools)

    def invoke(self, messages, **kwargs):
        self.invocations.append((messages, kwargs))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def _provider(client=None, factory=None):
    if factory is None:
        client = client or FakeChatGroq()
        factory = lambda **kwargs: client
    return GroqProvider(
        model="openai/gpt-oss-120b",
        api_key="synthetic-test-key",
        client_factory=factory,
    )


def test_groq_converts_prior_tool_history_and_normalizes_response():
    client = FakeChatGroq()
    client.results.append(
        SimpleNamespace(
            content="Found an event.",
            tool_calls=[
                {
                    "id": "call-current",
                    "name": "check_calendar",
                    "args": '{"time_range":"tomorrow"}',
                }
            ],
            invalid_tool_calls=[],
            response_metadata={
                "finish_reason": "tool_calls",
                "model_name": "openai/gpt-oss-120b",
            },
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 5,
                "total_tokens": 17,
            },
        )
    )
    provider = _provider(client)
    definition = ToolDefinition(
        name="check_calendar",
        description="Read calendar events.",
        json_schema={
            "type": "object",
            "properties": {"time_range": {"type": "string"}},
        },
    )

    response = provider.invoke(
        InferenceRequest(
            messages=[
                ChatMessage(role="system", content="Be concise."),
                ChatMessage(role="user", content="Check tomorrow."),
                ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call-prior",
                            name="check_calendar",
                            arguments={"time_range": "today"},
                        )
                    ],
                ),
                ChatMessage(
                    role="tool",
                    content="No meetings.",
                    tool_call_id="call-prior",
                    name="check_calendar",
                ),
            ],
            tools=[definition],
            temperature=0.0,
            max_output_tokens=150,
        )
    )

    sent_messages, invoke_kwargs = client.invocations[0]
    assert isinstance(sent_messages[0], SystemMessage)
    assert isinstance(sent_messages[1], HumanMessage)
    assert isinstance(sent_messages[2], AIMessage)
    assert sent_messages[2].tool_calls[0] == {
        "name": "check_calendar",
        "args": {"time_range": "today"},
        "id": "call-prior",
        "type": "tool_call",
    }
    assert isinstance(sent_messages[3], ToolMessage)
    assert sent_messages[3].tool_call_id == "call-prior"
    assert sent_messages[3].name == "check_calendar"
    assert client.bound_tools == [
        {
            "type": "function",
            "function": {
                "name": "check_calendar",
                "description": "Read calendar events.",
                "parameters": {
                    "type": "object",
                    "properties": {"time_range": {"type": "string"}},
                },
            },
        }
    ]
    assert client.bound_invocations == [
        {
            "tools": client.bound_tools,
            "messages": sent_messages,
            "kwargs": {
                "temperature": 0.0,
                "max_tokens": 150,
                "timeout": 60.0,
            },
        }
    ]
    assert invoke_kwargs == {
        "temperature": 0.0,
        "max_tokens": 150,
        "timeout": 60.0,
    }
    assert response.content == "Found an event."
    assert response.provider == "groq"
    assert response.model == "openai/gpt-oss-120b"
    assert response.finish_reason == "tool_calls"
    assert response.usage.input_tokens == 12
    assert response.usage.output_tokens == 5
    assert response.usage.total_tokens == 17
    assert response.tool_calls[0] == ToolCall(
        id="call-current",
        name="check_calendar",
        arguments={"time_range": "tomorrow"},
    )


def test_groq_does_not_bind_tools_when_request_has_none():
    client = FakeChatGroq()
    client.results.append(SimpleNamespace(content="Hello.", tool_calls=[]))
    provider = _provider(client)

    assert provider.invoke(
        InferenceRequest(messages=[ChatMessage(role="user", content="Hello")])
    ).content == "Hello."
    assert client.bind_count == 0
    assert client.bound_invocations == []


def test_groq_normalizes_text_blocks_and_fallback_usage_metadata():
    client = FakeChatGroq()
    client.results.append(
        SimpleNamespace(
            content=[
                {"type": "text", "text": "First "},
                {"type": "text", "text": "second."},
                {"type": "image", "data": "ignored"},
            ],
            tool_calls=[],
            response_metadata={
                "model_name": "openai/gpt-oss-120b",
                "finish_reason": "stop",
                "token_usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 4,
                    "total_tokens": 12,
                },
            },
        )
    )

    response = _provider(client).invoke(
        InferenceRequest(messages=[ChatMessage(role="user", content="Hello")])
    )

    assert response.content == "First second."
    assert response.finish_reason == "stop"
    assert response.usage.input_tokens == 8
    assert response.usage.output_tokens == 4
    assert response.usage.total_tokens == 12


def test_groq_marks_malformed_structured_calls_invalid():
    client = FakeChatGroq()
    client.results.append(
        SimpleNamespace(
            content="",
            tool_calls=[
                {"id": "call-1", "name": "check_calendar", "args": "not-json"}
            ],
            invalid_tool_calls=[],
        )
    )

    response = _provider(client).invoke(
        InferenceRequest(messages=[ChatMessage(role="user", content="Check.")])
    )

    assert response.tool_calls == []
    assert response.invalid_tool_calls == ["malformed structured tool call"]


@pytest.mark.parametrize(
    "timeout",
    [0, -1, float("nan"), float("inf"), True, "3"],
)
def test_groq_rejects_invalid_request_timeouts(timeout):
    provider = _provider()

    with pytest.raises(ValueError, match="positive finite number"):
        provider.invoke(
            InferenceRequest(
                messages=[ChatMessage(role="user", content="Hello")],
                timeout_seconds=timeout,
            )
        )


def test_groq_uses_one_client_and_passes_each_request_timeout():
    clients = []
    factory_kwargs = []

    def factory(**kwargs):
        factory_kwargs.append(kwargs)
        client = FakeChatGroq(**kwargs)
        client.results.extend([SimpleNamespace(content="Done.", tool_calls=[])] * 2)
        clients.append(client)
        return client

    provider = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key="synthetic-test-key",
        client_factory=factory,
    )

    for timeout in (3.5, 1.25):
        response = provider.invoke(
            InferenceRequest(
                messages=[ChatMessage(role="user", content="Hello")],
                timeout_seconds=timeout,
            )
        )
        assert response.content == "Done."

    assert len(factory_kwargs) == 1
    assert factory_kwargs[0]["timeout"] == 60.0
    assert all(kwargs["max_retries"] == 0 for kwargs in factory_kwargs)
    assert all(kwargs["base_url"] == GROQ_API_BASE_URL for kwargs in factory_kwargs)
    assert clients[0].init_kwargs["model"] == "openai/gpt-oss-120b"
    assert [kwargs["timeout"] for _, kwargs in clients[0].invocations] == [
        3.5,
        1.25,
    ]


def test_groq_injects_api_key_and_pins_endpoint_independent_of_environment(
    monkeypatch,
):
    received = []
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-environment-key")
    monkeypatch.setenv("GROQ_API_BASE", "https://invalid.example/api")
    monkeypatch.setenv("GROQ_BASE_URL", "https://invalid.example/v1")

    provider = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key="synthetic-test-key",
        client_factory=lambda **kwargs: received.append(kwargs) or FakeChatGroq(),
    )

    assert provider is not None
    assert received[0]["api_key"] == "synthetic-test-key"
    assert received[0]["max_retries"] == 0
    assert received[0]["base_url"] == GROQ_API_BASE_URL
    assert received[0]["base_url"] != "https://invalid.example/api"


def _status_error(error_type, status_code, secret):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return error_type(
        f"synthetic provider detail {secret}",
        response=response,
        body={"message": secret, "authorization": secret},
    )


@pytest.mark.parametrize(
    ("error", "expected_type"),
    [
        (
            groq.APITimeoutError(
                request=httpx.Request(
                    "POST", "https://api.groq.com/openai/v1/chat/completions"
                )
            ),
            InferenceTimeoutError,
        ),
        (
            groq.APIConnectionError(
                message="synthetic provider detail",
                request=httpx.Request(
                    "POST", "https://api.groq.com/openai/v1/chat/completions"
                ),
            ),
            InferenceConnectionError,
        ),
        (
            _status_error(groq.AuthenticationError, 401, "synthetic-secret"),
            InferenceAuthenticationError,
        ),
        (
            _status_error(groq.PermissionDeniedError, 403, "synthetic-secret"),
            InferenceAuthenticationError,
        ),
        (
            _status_error(groq.RateLimitError, 429, "synthetic-secret"),
            InferenceRateLimitError,
        ),
        (
            _status_error(groq.APIStatusError, 402, "synthetic-secret"),
            InferenceRateLimitError,
        ),
        (
            _status_error(groq.BadRequestError, 400, "synthetic-secret"),
            InferenceInvalidRequestError,
        ),
        (
            _status_error(groq.NotFoundError, 404, "synthetic-secret"),
            InferenceInvalidRequestError,
        ),
        (
            _status_error(groq.APIStatusError, 503, "synthetic-secret"),
            InferenceServiceError,
        ),
    ],
)
def test_groq_errors_are_normalized_and_redacted(error, expected_type):
    client = FakeChatGroq()
    client.results.append(error)
    provider = _provider(client)

    with pytest.raises(expected_type) as raised:
        provider.invoke(
            InferenceRequest(messages=[ChatMessage(role="user", content="Hello")])
        )

    assert "synthetic-secret" not in str(raised.value)
    assert "synthetic provider detail" not in str(raised.value)
    assert raised.value.provider == "groq"
    assert raised.value.__cause__ is None


def test_groq_sdk_secrets_are_redacted_by_real_diagnostic_writer(
    monkeypatch, tmp_path
):
    from core import agent
    from core import tools as leo_tools

    body_secret = "SYNTHETIC_RESPONSE_BODY_SECRET"
    authorization_secret = "SYNTHETIC_AUTHORIZATION_HEADER_SECRET"
    key_secret = "SYNTHETIC_API_KEY_LIKE_SECRET"
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {authorization_secret}"},
    )
    response = httpx.Response(
        401,
        request=request,
        headers={"X-Authorization-Echo": authorization_secret},
    )
    sdk_error = groq.AuthenticationError(
        f"Rejected response included {body_secret} and {key_secret}",
        response=response,
        body={
            "message": body_secret,
            "authorization": authorization_secret,
            "api_key": key_secret,
        },
    )
    client = FakeChatGroq()
    client.results.append(sdk_error)
    provider = _provider(client)
    log_path = tmp_path / "leo.log"
    monkeypatch.setenv("LEO_LOG_PATH", str(log_path))
    monkeypatch.setattr(agent, "create_inference_provider", lambda: provider)
    monkeypatch.setattr(agent, "get_all_facts", lambda: [])
    monkeypatch.setattr(leo_tools, "ALL_TOOLS", [])
    monkeypatch.setattr(
        agent,
        "settings",
        SimpleNamespace(history_limit=12, tool_loop_limit=4),
    )

    graph = agent.build_leo()
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Explain a local setting."}]}
    )

    diagnostic = log_path.read_text(encoding="utf-8")
    response_text = result["messages"][-1].content
    for secret in (body_secret, authorization_secret, key_secret):
        assert secret not in diagnostic
        assert secret not in response_text
    assert "Groq rejected its stored credentials" in response_text
    assert "[groq request]" in diagnostic
    assert "Groq rejected its stored credentials or request permissions." in diagnostic
