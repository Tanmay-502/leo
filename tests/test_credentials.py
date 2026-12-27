import ctypes

import pytest

from core import credentials


class FakeCredentialApi:
    def __init__(self):
        self.secret = None
        self.target = None
        self.write_result = True
        self.last_error = 1168
        self.free_calls = 0
        self.written_credential = None

    def CredWriteW(self, credential_pointer, flags):
        credential = ctypes.cast(
            credential_pointer, ctypes.POINTER(credentials._CredentialW)
        ).contents
        self.written_credential_pointer = credential_pointer
        self.target = credential.TargetName
        self.secret = ctypes.string_at(
            credential.CredentialBlob, credential.CredentialBlobSize
        )
        self.persist = credential.Persist
        return self.write_result

    def CredReadW(self, target, credential_type, flags, output_pointer):
        if self.secret is None or target != self.target:
            return False
        buffer = (ctypes.c_ubyte * len(self.secret)).from_buffer_copy(self.secret)
        credential = credentials._CredentialW()
        credential.Type = credential_type
        credential.TargetName = target
        credential.CredentialBlobSize = len(self.secret)
        credential.CredentialBlob = ctypes.cast(
            buffer, ctypes.POINTER(ctypes.c_ubyte)
        )
        self._credential = credential
        self._buffer = buffer
        self._credential_pointer = ctypes.pointer(credential)
        ctypes.cast(
            output_pointer,
            ctypes.POINTER(ctypes.POINTER(credentials._CredentialW)),
        )[0] = self._credential_pointer
        return True

    def CredDeleteW(self, target, credential_type, flags):
        if self.secret is None or target != self.target:
            return False
        self.secret = None
        return True

    def CredFree(self, credential_pointer):
        self.free_calls += 1


def test_groq_key_uses_mocked_windows_credential_storage(monkeypatch):
    api = FakeCredentialApi()
    store = credentials.WindowsCredentialStore(api=api)
    key = "test-secret-not-for-logs"
    monkeypatch.setattr(credentials.ctypes, "get_last_error", lambda: 1168)

    credentials.store_groq_api_key(key, store=store)

    assert api.target == credentials.GROQ_CREDENTIAL_TARGET
    assert api.persist == 2
    written_credential = ctypes.cast(
        api.written_credential_pointer,
        ctypes.POINTER(credentials._CredentialW),
    ).contents
    assert ctypes.string_at(
        written_credential.CredentialBlob,
        written_credential.CredentialBlobSize,
    ) == b"\x00" * written_credential.CredentialBlobSize
    assert credentials.get_groq_api_key(store=store) == key
    assert api.free_calls == 1
    assert credentials.delete_groq_api_key(store=store) is True
    assert credentials.get_groq_api_key(store=store) is None


def test_missing_groq_key_is_reported_as_missing(monkeypatch):
    api = FakeCredentialApi()
    store = credentials.WindowsCredentialStore(api=api)
    monkeypatch.setattr(credentials.ctypes, "get_last_error", lambda: 1168)

    assert credentials.get_groq_api_key(store=store) is None
    assert credentials.delete_groq_api_key(store=store) is False


def test_credential_storage_errors_never_include_the_secret(caplog):
    api = FakeCredentialApi()
    api.write_result = False
    store = credentials.WindowsCredentialStore(api=api)
    secret = "test-secret-not-for-logs"

    with pytest.raises(credentials.CredentialStoreUnavailable) as raised:
        credentials.store_groq_api_key(secret, store=store)

    assert secret not in str(raised.value)
    assert secret not in caplog.text


def test_access_denied_and_api_failures_are_sanitized(monkeypatch):
    api = FakeCredentialApi()
    store = credentials.WindowsCredentialStore(api=api)
    secret = "test-secret-not-for-logs"
    api.CredReadW = lambda *args: False
    api.CredDeleteW = lambda *args: False
    monkeypatch.setattr(credentials.ctypes, "get_last_error", lambda: 5)

    with pytest.raises(
        credentials.CredentialStoreUnavailable,
        match="could not be read",
    ) as read_error:
        store.get(credentials.GROQ_CREDENTIAL_TARGET)
    with pytest.raises(
        credentials.CredentialStoreUnavailable,
        match="could not be deleted",
    ) as delete_error:
        store.delete(credentials.GROQ_CREDENTIAL_TARGET)

    def fail_write(*args):
        raise RuntimeError(secret)

    api.CredWriteW = fail_write
    with pytest.raises(
        credentials.CredentialStoreUnavailable,
        match="could not be stored",
    ) as write_error:
        store.store(credentials.GROQ_CREDENTIAL_TARGET, secret)

    assert all(
        secret not in str(error)
        for error in (read_error.value, delete_error.value, write_error.value)
    )


def test_malformed_stored_credential_is_rejected_and_freed():
    api = FakeCredentialApi()
    api.target = credentials.GROQ_CREDENTIAL_TARGET
    api.secret = b"\xff"
    store = credentials.WindowsCredentialStore(api=api)

    with pytest.raises(
        credentials.CredentialStoreUnavailable,
        match="invalid or unreadable",
    ):
        store.get(credentials.GROQ_CREDENTIAL_TARGET)

    assert api.free_calls == 1


def test_invalid_utf8_secret_is_not_echoed_in_error():
    api = FakeCredentialApi()
    store = credentials.WindowsCredentialStore(api=api)
    invalid_secret = "key-prefix-\ud800"

    with pytest.raises(ValueError, match="valid UTF-8 text") as raised:
        store.store(credentials.GROQ_CREDENTIAL_TARGET, invalid_secret)

    assert "key-prefix" not in str(raised.value)


def test_non_windows_credential_store_fails_closed(monkeypatch):
    monkeypatch.setattr(credentials.os, "name", "posix")

    with pytest.raises(
        credentials.CredentialStoreUnavailable,
        match="unavailable on this platform",
    ):
        credentials.WindowsCredentialStore()
