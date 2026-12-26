from core import agent
from core.agent import (
    _create_ollama_llm,
    clean_response,
    is_greeting,
    try_handle_remember,
)


def test_agent_helpers(monkeypatch):
    assert is_greeting("Hello, Leo")
    assert clean_response("") == "Sorry, I didn't catch that clearly. Could you repeat it?"
    saved = []
    monkeypatch.setattr("core.agent.save_fact", saved.append)
    assert "remember" in try_handle_remember("Remember that I like tea")
    assert saved == ["I like tea"]


def test_chat_ollama_receives_keep_alive(monkeypatch):
    monkeypatch.setattr(
        agent,
        "settings",
        type(
            "Settings",
            (),
            {
                "model": "llama3.2",
                "ollama_url": "http://127.0.0.1:11434",
                "ollama_keep_alive": "10m",
            },
        )(),
    )
    calls = []

    class FakeChatOllama:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    _create_ollama_llm(FakeChatOllama)

    assert calls == [
        {
            "model": "llama3.2",
            "base_url": "http://127.0.0.1:11434",
            "keep_alive": "10m",
            "temperature": 0,
            "num_predict": 150,
        }
    ]
