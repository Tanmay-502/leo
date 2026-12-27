import sys
from types import ModuleType, SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from httpx import ReadTimeout

from core.inference import (
    ChatMessage,
    DEFAULT_TIMEOUT_SECONDS,
    InferenceRequest,
    ToolCall,
    ToolDefinition,
)
from core.providers import ProviderUnavailableError, create_inference_provider
from core.providers.ollama import OllamaProvider


class FakeBoundRunnable:
    def __init__(self, client, tools):
        self.client = client
        self.tools = tools

    def invoke(self, messages, **kwargs):
        self.client.bound_invocations.append(
            {"tools": self.tools, "messages": messages, "kwargs": kwargs}
        )
        return self.client.invoke(messages, **kwargs)


class FakeChatOllama:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.bound_tools = None
        self.invocations = []
        self.bound_invocations = []
        self.results = []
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


def test_ollama_factory_defaults_to_configured_local_provider(monkeypatch):
    from core import credentials

    monkeypatch.setattr(
        credentials,
        "get_groq_api_key",
        lambda: pytest.fail("Local Ollama selection must not read cloud credentials"),
    )
    monkeypatch.setattr(
        "core.config.settings",
        SimpleNamespace(
            model="llama3.2",
            ollama_url="http://127.0.0.1:11434",
            ollama_keep_alive="10m",
            inference_provider="ollama",
            cloud_enabled=False,
        ),
    )
    ollama_module = ModuleType("langchain_ollama")
    ollama_module.ChatOllama = FakeChatOllama
    monkeypatch.setitem(sys.modules, "langchain_ollama", ollama_module)

    provider = create_inference_provider()

    assert isinstance(provider, OllamaProvider)
    assert provider._client.init_kwargs == {
        "model": "llama3.2",
        "base_url": "http://127.0.0.1:11434",
        "keep_alive": "10m",
        "temperature": 0,
        "num_predict": 150,
        "sync_client_kwargs": {"timeout": DEFAULT_TIMEOUT_SECONDS},
    }


@pytest.mark.parametrize(
    ("credential_error", "message"),
    [
        (None, "Groq API key is not configured"),
        (RuntimeError("secret-token"), "Secure Windows Credential Manager"),
    ],
)
def test_groq_provider_fails_closed_without_secure_credentials(
    monkeypatch, credential_error, message
):
    from core import credentials

    monkeypatch.setattr(
        "core.config.settings",
        SimpleNamespace(
            inference_provider="groq",
            cloud_enabled=True,
            model="llama3.2",
            ollama_url="http://127.0.0.1:11434",
            ollama_keep_alive="5m",
        ),
    )

    def get_key():
        if credential_error is not None:
            raise credentials.CredentialStoreUnavailable(str(credential_error))
        return None

    monkeypatch.setattr(credentials, "get_groq_api_key", get_key)

    with pytest.raises(ProviderUnavailableError, match=message) as raised:
        create_inference_provider()

    assert "secret-token" not in str(raised.value)


def test_groq_selection_never_falls_back_or_sends_inference(monkeypatch):
    from core import credentials

    monkeypatch.setattr(
        "core.config.settings",
        SimpleNamespace(
            inference_provider="groq",
            cloud_enabled=True,
            model="llama3.2",
            ollama_url="http://127.0.0.1:11434",
            ollama_keep_alive="5m",
        ),
    )
    secret = "test-groq-key"
    monkeypatch.setattr(credentials, "get_groq_api_key", lambda: secret)

    with pytest.raises(ProviderUnavailableError, match="no request was sent") as raised:
        create_inference_provider()

    assert secret not in str(raised.value)
    traceback = raised.value.__traceback__
    factory_frame_seen = False
    while traceback is not None:
        if traceback.tb_frame.f_code.co_name == "create_inference_provider":
            factory_frame_seen = True
            assert "api_key" not in traceback.tb_frame.f_locals
            assert secret not in traceback.tb_frame.f_locals.values()
        traceback = traceback.tb_next
    assert factory_frame_seen


def test_ollama_converts_messages_tools_and_structured_response():
    client = FakeChatOllama()
    client.results.append(
        SimpleNamespace(
            content="Found an event.",
            tool_calls=[
                {
                    "id": "call-1",
                    "name": "check_calendar",
                    "args": '{"time_range":"tomorrow"}',
                }
            ],
            invalid_tool_calls=[],
            response_metadata={"done_reason": "stop"},
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 5,
                "total_tokens": 17,
            },
        )
    )
    provider = OllamaProvider(
        model="llama3.2",
        base_url="http://127.0.0.1:11434",
        keep_alive="5m",
        client_factory=lambda **kwargs: client,
    )
    request = InferenceRequest(
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Check tomorrow."),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="prior-call",
                        name="check_calendar",
                        arguments={"time_range": "today"},
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                content="No meetings.",
                tool_call_id="prior-call",
                name="check_calendar",
            ),
        ],
        tools=[
            ToolDefinition(
                name="check_calendar",
                description="Read calendar events.",
                json_schema={
                    "type": "object",
                    "properties": {"time_range": {"type": "string"}},
                },
            )
        ],
    )

    result = provider.invoke(request)

    sent_messages, invoke_kwargs = client.invocations[0]
    assert isinstance(sent_messages[0], SystemMessage)
    assert isinstance(sent_messages[1], HumanMessage)
    assert isinstance(sent_messages[2], AIMessage)
    assert sent_messages[2].tool_calls[0]["id"] == "prior-call"
    assert isinstance(sent_messages[3], ToolMessage)
    assert sent_messages[3].tool_call_id == "prior-call"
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
    assert invoke_kwargs == {"temperature": 0.0, "num_predict": 150}
    assert client.bound_invocations == [
        {
            "tools": client.bound_tools,
            "messages": sent_messages,
            "kwargs": invoke_kwargs,
        }
    ]
    assert result.content == "Found an event."
    assert result.provider == "ollama"
    assert result.model == "llama3.2"
    assert result.finish_reason == "stop"
    assert result.usage.input_tokens == 12
    assert result.tool_calls == [
        ToolCall(
            id="call-1",
            name="check_calendar",
            arguments={"time_range": "tomorrow"},
        )
    ]


def test_ollama_reuses_client_and_skips_binding_without_tools():
    client = FakeChatOllama()
    client.results.extend(
        [
            SimpleNamespace(content="One.", tool_calls=[]),
            SimpleNamespace(content="Two.", tool_calls=[]),
        ]
    )
    creations = []

    def client_factory(**kwargs):
        creations.append(kwargs)
        return client

    provider = OllamaProvider(
        model="llama3.2",
        base_url="http://127.0.0.1:11434",
        keep_alive=300,
        client_factory=client_factory,
    )
    request = InferenceRequest(messages=[ChatMessage(role="user", content="Hi")])

    assert provider.invoke(request).content == "One."
    assert provider.invoke(request).content == "Two."
    assert len(creations) == 1
    assert client.bind_count == 0


def test_ollama_preserves_provider_exceptions():
    failure = OSError("connection refused")
    client = FakeChatOllama()
    client.results.append(failure)
    provider = OllamaProvider(
        model="llama3.2",
        base_url="http://127.0.0.1:11434",
        keep_alive="5m",
        client_factory=lambda **kwargs: client,
    )

    with pytest.raises(OSError) as raised:
        provider.invoke(
            InferenceRequest(messages=[ChatMessage(role="user", content="Hi")])
        )

    assert raised.value is failure


def test_ollama_uses_request_timeout_and_reuses_matching_client():
    clients = []

    def client_factory(**kwargs):
        client = FakeChatOllama(**kwargs)
        client.results.extend(
            [
                SimpleNamespace(content="Timed response.", tool_calls=[]),
                SimpleNamespace(content="Timed response.", tool_calls=[]),
            ]
        )
        clients.append(client)
        return client

    provider = OllamaProvider(
        model="llama3.2",
        base_url="http://127.0.0.1:11434",
        keep_alive="5m",
        client_factory=client_factory,
    )
    request = InferenceRequest(
        messages=[ChatMessage(role="user", content="Hi")],
        timeout_seconds=2.5,
    )

    assert provider.invoke(request).content == "Timed response."
    assert provider.invoke(request).content == "Timed response."
    assert len(clients) == 2
    assert clients[0].init_kwargs["sync_client_kwargs"] == {
        "timeout": DEFAULT_TIMEOUT_SECONDS
    }
    assert clients[1].init_kwargs["sync_client_kwargs"] == {"timeout": 2.5}
    assert len(clients[1].invocations) == 2


def test_ollama_timeout_exception_propagates_from_sync_client():
    failure = ReadTimeout("request timed out")
    client = FakeChatOllama()
    client.results.append(failure)
    provider = OllamaProvider(
        model="llama3.2",
        base_url="http://127.0.0.1:11434",
        keep_alive="5m",
        client_factory=lambda **kwargs: client,
    )

    with pytest.raises(ReadTimeout) as raised:
        provider.invoke(
            InferenceRequest(
                messages=[ChatMessage(role="user", content="Hi")],
                timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
            )
        )

    assert raised.value is failure


def test_ollama_marks_malformed_structured_calls_invalid():
    client = FakeChatOllama()
    client.results.append(
        SimpleNamespace(
            content="",
            tool_calls=[
                {
                    "id": "call-1",
                    "name": "check_calendar",
                    "args": "not json",
                }
            ],
            invalid_tool_calls=[],
        )
    )
    provider = OllamaProvider(
        model="llama3.2",
        base_url="http://127.0.0.1:11434",
        keep_alive="5m",
        client_factory=lambda **kwargs: client,
    )

    result = provider.invoke(
        InferenceRequest(messages=[ChatMessage(role="user", content="Hi")])
    )

    assert result.tool_calls == []
    assert result.invalid_tool_calls == ["malformed structured tool call"]
