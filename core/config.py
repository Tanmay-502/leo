"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_APPROVAL_TIMEOUT_SECONDS = 120
MAX_APPROVAL_TIMEOUT_SECONDS = 3600
DEFAULT_TOOL_LOOP_LIMIT = 4
MAX_TOOL_LOOP_LIMIT = 10
DEFAULT_OLLAMA_KEEP_ALIVE = "5m"
DEFAULT_INFERENCE_PROVIDER = "ollama"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED_INFERENCE_PROVIDERS = frozenset({"ollama", "groq"})
OLLAMA_KEEP_ALIVE_RE = re.compile(
    r"^(?:(?:[1-9]\d*)(?:ms|us|ns|h|m|s))+$"
)


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _bool_env(value: str | None, name: str, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"{name} must be true or false")


def _ollama_keep_alive_env(value: str | None) -> int | str:
    raw = DEFAULT_OLLAMA_KEEP_ALIVE if value is None else value.strip()
    if raw == "":
        raise ValueError(
            "LEO_OLLAMA_KEEP_ALIVE must be a positive duration "
            "(for example '5m', '300', or '1h30m')."
        )
    if raw.isdigit():
        seconds = int(raw)
        if seconds > 0:
            return seconds
    else:
        normalized = raw.lower()
        if OLLAMA_KEEP_ALIVE_RE.fullmatch(normalized):
            return normalized
    raise ValueError(
        "LEO_OLLAMA_KEEP_ALIVE must be a positive finite duration "
        "(for example '5m', '300', or '1h30m'); '0', '-1', and "
        "indefinite retention are not allowed."
    )


@dataclass(frozen=True)
class Settings:
    inference_provider: str
    cloud_enabled: bool
    model: str
    groq_model: str
    ollama_url: str
    ollama_keep_alive: int | str
    db_path: Path
    mic_index: int | None
    whisper_model: str
    tts_provider: str
    tts_voice: str
    tts_rate: str
    history_limit: int
    tool_loop_limit: int
    approval_timeout_seconds: int
    google_credentials_path: Path
    google_token_path: Path

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        values = os.environ if env is None else env
        if env is None:
            load_dotenv()
        inference_provider = values.get(
            "LEO_INFERENCE_PROVIDER", DEFAULT_INFERENCE_PROVIDER
        ).strip().lower()
        if inference_provider not in SUPPORTED_INFERENCE_PROVIDERS:
            raise ValueError(
                "LEO_INFERENCE_PROVIDER must be one of: ollama, groq"
            )
        cloud_enabled = _bool_env(
            values.get("LEO_CLOUD_ENABLED"), "LEO_CLOUD_ENABLED", False
        )
        if inference_provider == "groq" and not cloud_enabled:
            raise ValueError(
                "LEO_CLOUD_ENABLED must be true to select the Groq provider"
            )
        groq_model = values.get("LEO_GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
        if not groq_model:
            raise ValueError("LEO_GROQ_MODEL must be a non-empty model ID")
        db_path = Path(values.get("LEO_DB_PATH", "leo.db")).expanduser()
        mic_value = values.get("LEO_MIC_INDEX")
        mic_index = int(mic_value) if mic_value else None
        history_limit = int(values.get("LEO_HISTORY_LIMIT", "12"))
        if history_limit < 1:
            raise ValueError("LEO_HISTORY_LIMIT must be positive")
        raw_tool_loop_limit = values.get("LEO_TOOL_LOOP_LIMIT")
        try:
            tool_loop_limit = (
                DEFAULT_TOOL_LOOP_LIMIT
                if raw_tool_loop_limit is None
                else int(raw_tool_loop_limit)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "LEO_TOOL_LOOP_LIMIT must be an integer between 1 and "
                f"{MAX_TOOL_LOOP_LIMIT}"
            ) from exc
        if not 1 <= tool_loop_limit <= MAX_TOOL_LOOP_LIMIT:
            raise ValueError(
                "LEO_TOOL_LOOP_LIMIT must be between 1 and "
                f"{MAX_TOOL_LOOP_LIMIT}"
            )
        approval_timeout_seconds = int(
            values.get(
                "LEO_APPROVAL_TIMEOUT_SECONDS",
                str(DEFAULT_APPROVAL_TIMEOUT_SECONDS),
            )
        )
        if not 1 <= approval_timeout_seconds <= MAX_APPROVAL_TIMEOUT_SECONDS:
            raise ValueError(
                "LEO_APPROVAL_TIMEOUT_SECONDS must be between 1 and "
                f"{MAX_APPROVAL_TIMEOUT_SECONDS}"
            )
        return cls(
            inference_provider=inference_provider,
            cloud_enabled=cloud_enabled,
            model=values.get("LEO_OLLAMA_MODEL", "llama3.2"),
            groq_model=groq_model,
            ollama_url=values.get("LEO_OLLAMA_URL", "http://127.0.0.1:11434"),
            ollama_keep_alive=_ollama_keep_alive_env(
                values.get("LEO_OLLAMA_KEEP_ALIVE")
            ),
            db_path=db_path,
            mic_index=mic_index,
            whisper_model=values.get("LEO_WHISPER_MODEL", "small"),
            tts_provider=values.get("LEO_TTS_PROVIDER", "offline"),
            tts_voice=values.get("LEO_TTS_VOICE", "en-US-AndrewNeural"),
            tts_rate=values.get("LEO_TTS_RATE", "+0%"),
            history_limit=history_limit,
            tool_loop_limit=tool_loop_limit,
            approval_timeout_seconds=approval_timeout_seconds,
            google_credentials_path=Path(
                values.get("LEO_GOOGLE_CREDENTIALS", "credentials.json")
            ).expanduser(),
            google_token_path=Path(
                values.get("LEO_GOOGLE_TOKEN", "token.json")
            ).expanduser(),
        )


settings = Settings.from_env()
