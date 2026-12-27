import subprocess

import pytest

from core.config import DEFAULT_GROQ_MODEL, Settings
from core import tools


def test_settings_are_configurable():
    settings = Settings.from_env({"LEO_OLLAMA_MODEL": "qwen", "LEO_HISTORY_LIMIT": "5"})
    assert settings.model == "qwen"
    assert settings.history_limit == 5


def test_inference_provider_defaults_to_local_ollama_with_cloud_disabled():
    settings = Settings.from_env({})

    assert settings.inference_provider == "ollama"
    assert settings.cloud_enabled is False


@pytest.mark.parametrize("value", ["", "openai", "Ollama cloud"])
def test_inference_provider_rejects_unknown_or_unavailable_values(value):
    with pytest.raises(ValueError, match="LEO_INFERENCE_PROVIDER"):
        Settings.from_env({"LEO_INFERENCE_PROVIDER": value})


def test_groq_provider_requires_explicit_cloud_enablement():
    with pytest.raises(ValueError, match="LEO_CLOUD_ENABLED"):
        Settings.from_env({"LEO_INFERENCE_PROVIDER": "groq"})

    settings = Settings.from_env(
        {"LEO_INFERENCE_PROVIDER": "GROQ", "LEO_CLOUD_ENABLED": "true"}
    )
    assert settings.inference_provider == "groq"
    assert settings.cloud_enabled is True
    assert settings.groq_model == DEFAULT_GROQ_MODEL


def test_groq_model_is_configurable_and_must_not_be_blank():
    settings = Settings.from_env({"LEO_GROQ_MODEL": "custom-model"})
    assert settings.groq_model == "custom-model"

    with pytest.raises(ValueError, match="LEO_GROQ_MODEL"):
        Settings.from_env({"LEO_GROQ_MODEL": "  "})


@pytest.mark.parametrize("value", ["", "yes", "on", "2"])
def test_cloud_enablement_rejects_ambiguous_values(value):
    with pytest.raises(ValueError, match="LEO_CLOUD_ENABLED"):
        Settings.from_env({"LEO_CLOUD_ENABLED": value})


def test_tool_loop_limit_defaults_and_accepts_bounds():
    assert Settings.from_env({}).tool_loop_limit == 4
    assert Settings.from_env({"LEO_TOOL_LOOP_LIMIT": "1"}).tool_loop_limit == 1
    assert Settings.from_env({"LEO_TOOL_LOOP_LIMIT": "10"}).tool_loop_limit == 10


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "-1",
        "11",
        "1000000000000000000000000000000000000000000000",
        "many",
        "1.5",
    ],
)
def test_tool_loop_limit_rejects_values_outside_integer_range(value):
    with pytest.raises(ValueError, match="LEO_TOOL_LOOP_LIMIT"):
        Settings.from_env({"LEO_TOOL_LOOP_LIMIT": value})


def test_ollama_keep_alive_defaults_to_five_minutes():
    settings = Settings.from_env({})
    assert settings.ollama_keep_alive == "5m"


def test_ollama_keep_alive_accepts_custom_values():
    assert Settings.from_env({"LEO_OLLAMA_KEEP_ALIVE": "300"}).ollama_keep_alive == 300
    assert Settings.from_env({"LEO_OLLAMA_KEEP_ALIVE": "1h30m"}).ollama_keep_alive == "1h30m"
    assert Settings.from_env({"LEO_OLLAMA_KEEP_ALIVE": "30S"}).ollama_keep_alive == "30s"


@pytest.mark.parametrize(
    "value",
    ["", "0", "-1", "forever", "5 minutes", "-5m", "0m"],
)
def test_ollama_keep_alive_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="LEO_OLLAMA_KEEP_ALIVE"):
        Settings.from_env({"LEO_OLLAMA_KEEP_ALIVE": value})


def test_approval_timeout_is_configurable_and_bounded():
    settings = Settings.from_env({"LEO_APPROVAL_TIMEOUT_SECONDS": "30"})
    assert settings.approval_timeout_seconds == 30
    with pytest.raises(ValueError, match="LEO_APPROVAL_TIMEOUT_SECONDS"):
        Settings.from_env({"LEO_APPROVAL_TIMEOUT_SECONDS": "3601"})


def test_weather_failure_is_honest(monkeypatch):
    def fail(*args, **kwargs):
        raise tools.requests.Timeout()
    monkeypatch.setattr(tools.requests, "get", fail)
    assert "couldn't fetch weather" in tools.get_weather.invoke({"city": "Indore"}).lower()


def test_open_app_uses_safe_subprocess(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda command, shell: calls.append((command, shell)))
    assert "Opening" in tools.open_app.invoke({"app_name": "Notepad"})
    assert calls == [(["notepad"], False)]
    assert "don't know" in tools.open_app.invoke({"app_name": "cmd.exe"})
