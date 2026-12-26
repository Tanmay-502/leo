import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from core import voice


@pytest.fixture(autouse=True)
def reset_whisper_cache(monkeypatch):
    monkeypatch.setattr(voice, "_whisper_model_cache", None)


def set_whisper_model(monkeypatch, model_name="small"):
    monkeypatch.setattr(
        voice, "settings", SimpleNamespace(whisper_model=model_name, mic_index=None)
    )


def install_whisper_factory(monkeypatch, factory):
    module = ModuleType("faster_whisper")
    module.WhisperModel = factory
    monkeypatch.setitem(sys.modules, "faster_whisper", module)


def install_audio(monkeypatch, audio):
    module = ModuleType("sounddevice")
    module.default = SimpleNamespace(device=None)
    module.rec_calls = []

    def record(*args, **kwargs):
        module.rec_calls.append((args, kwargs))
        return audio

    module.rec = record
    module.wait = lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    return module


def test_listen_initializes_lazily_and_reuses_model(monkeypatch):
    audio = np.ones(1600, dtype=np.float32)
    sounddevice = install_audio(monkeypatch, audio)
    monkeypatch.setattr(
        voice, "settings", SimpleNamespace(whisper_model="small", mic_index=2)
    )

    initializations = []
    transcriptions = []

    class FakeModel:
        def transcribe(self, samples, *, language, initial_prompt):
            transcriptions.append((samples, language, initial_prompt))
            return iter([SimpleNamespace(text="Hello there")]), None

    def factory(*args, **kwargs):
        initializations.append((args, kwargs))
        return FakeModel()

    install_whisper_factory(monkeypatch, factory)
    states = []

    assert voice.listen(
        duration=1, on_transcribing=lambda: states.append("transcribing")
    ) == "hello there"
    assert voice.listen(duration=1) == "hello there"

    assert len(initializations) == 1
    assert initializations[0] == (
        ("small",),
        {"device": "auto", "compute_type": "int8"},
    )
    assert len(transcriptions) == 2
    assert all(item[1:] == ("en", voice.WHISPER_HINT) for item in transcriptions)
    assert sounddevice.rec_calls == [
        ((16000,), {"samplerate": 16000, "channels": 1, "dtype": "float32"}),
        ((16000,), {"samplerate": 16000, "channels": 1, "dtype": "float32"}),
    ]
    assert states == ["transcribing"]
    assert sounddevice.default.device == (2, None)


def test_silence_does_not_initialize_whisper(monkeypatch):
    set_whisper_model(monkeypatch)
    install_audio(monkeypatch, np.zeros(1600, dtype=np.float32))
    calls = []
    monkeypatch.setattr(voice, "_get_whisper_model", lambda: calls.append(True))

    assert voice.listen() == ""
    assert calls == []


def test_concurrent_requests_initialize_one_model(monkeypatch):
    set_whisper_model(monkeypatch)
    calls = []

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        time.sleep(0.03)
        return object()

    install_whisper_factory(monkeypatch, factory)
    barrier = threading.Barrier(8)

    def get_model():
        barrier.wait()
        return voice._get_whisper_model()

    with ThreadPoolExecutor(max_workers=8) as executor:
        models = list(executor.map(lambda _: get_model(), range(8)))

    assert len(calls) == 1
    assert all(model is models[0] for model in models)


def test_configuration_changes_replace_cached_model(monkeypatch):
    set_whisper_model(monkeypatch, "small")
    calls = []

    def factory(*args, **kwargs):
        model = object()
        calls.append((args, kwargs, model))
        return model

    install_whisper_factory(monkeypatch, factory)
    small_model = voice._get_whisper_model()

    set_whisper_model(monkeypatch, "tiny")
    tiny_model = voice._get_whisper_model()
    monkeypatch.setattr(voice, "_WHISPER_DEVICE", "cpu")
    cpu_model = voice._get_whisper_model()
    monkeypatch.setattr(voice, "_WHISPER_COMPUTE_TYPE", "float16")
    float16_model = voice._get_whisper_model()

    assert len({id(small_model), id(tiny_model), id(cpu_model), id(float16_model)}) == 4
    assert [item[:2] for item in calls] == [
        (("small",), {"device": "auto", "compute_type": "int8"}),
        (("tiny",), {"device": "auto", "compute_type": "int8"}),
        (("tiny",), {"device": "cpu", "compute_type": "int8"}),
        (("tiny",), {"device": "cpu", "compute_type": "float16"}),
    ]
    assert voice._whisper_model_cache[1] is float16_model


def test_initialization_failure_is_actionable_and_not_cached(monkeypatch):
    set_whisper_model(monkeypatch, "small")
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(args[0])
        if args[0] == "tiny":
            raise ValueError("model weights unavailable")
        return object()

    install_whisper_factory(monkeypatch, fail)
    voice._get_whisper_model()
    set_whisper_model(monkeypatch, "tiny")

    with pytest.raises(
        RuntimeError, match="Whisper model initialization failed"
    ) as exc:
        voice._get_whisper_model()

    assert attempts == ["small", "tiny"]
    assert "tiny" in str(exc.value)
    assert isinstance(exc.value.__cause__, ValueError)
    assert voice._whisper_model_cache is None
