"""Secure storage for provider credentials on Windows."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes

GROQ_CREDENTIAL_TARGET = "Leo/Groq/APIKey"
_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168
_MAX_CREDENTIAL_BLOB_SIZE = 5120


class CredentialStoreUnavailable(RuntimeError):
    """Raised when Windows Credential Manager cannot safely be used."""


class _FileTime(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class _CredentialW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", _FileTime),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


class WindowsCredentialStore:
    """Read and write generic credentials through the Windows native API."""

    def __init__(self, api=None) -> None:
        if api is None:
            if os.name != "nt":
                raise CredentialStoreUnavailable(
                    "Windows Credential Manager is unavailable on this platform."
                )
            try:
                api = ctypes.WinDLL("Advapi32", use_last_error=True)
                api.CredWriteW.argtypes = [
                    ctypes.POINTER(_CredentialW),
                    wintypes.DWORD,
                ]
                api.CredWriteW.restype = wintypes.BOOL
                api.CredReadW.argtypes = [
                    wintypes.LPCWSTR,
                    wintypes.DWORD,
                    wintypes.DWORD,
                    ctypes.POINTER(ctypes.POINTER(_CredentialW)),
                ]
                api.CredReadW.restype = wintypes.BOOL
                api.CredDeleteW.argtypes = [
                    wintypes.LPCWSTR,
                    wintypes.DWORD,
                    wintypes.DWORD,
                ]
                api.CredDeleteW.restype = wintypes.BOOL
                api.CredFree.argtypes = [ctypes.c_void_p]
                api.CredFree.restype = None
            except (AttributeError, OSError, TypeError):
                raise CredentialStoreUnavailable(
                    "Windows Credential Manager is unavailable."
                ) from None
        self._api = api

    def store(self, target: str, secret: str) -> None:
        if not isinstance(secret, str) or not secret:
            raise ValueError("Credential must be a non-empty string")
        try:
            blob = bytearray(secret, "utf-8")
        except UnicodeEncodeError:
            raise ValueError("Credential must be valid UTF-8 text") from None
        if len(blob) > _MAX_CREDENTIAL_BLOB_SIZE:
            raise ValueError("Credential exceeds the Windows storage limit")

        buffer = (ctypes.c_ubyte * len(blob)).from_buffer(blob)
        credential = _CredentialW()
        credential.Type = _CRED_TYPE_GENERIC
        credential.TargetName = target
        credential.CredentialBlobSize = len(blob)
        credential.CredentialBlob = ctypes.cast(
            buffer, ctypes.POINTER(ctypes.c_ubyte)
        )
        credential.Persist = _CRED_PERSIST_LOCAL_MACHINE
        credential.UserName = "Leo"
        try:
            stored = self._api.CredWriteW(ctypes.byref(credential), 0)
        except Exception:
            raise CredentialStoreUnavailable(
                "Credential could not be stored in Windows Credential Manager."
            ) from None
        finally:
            blob[:] = b"\x00" * len(blob)
        if not stored:
            raise CredentialStoreUnavailable(
                "Credential could not be stored in Windows Credential Manager."
            )

    def get(self, target: str) -> str | None:
        credential_pointer = ctypes.POINTER(_CredentialW)()
        try:
            found = self._api.CredReadW(
                target,
                _CRED_TYPE_GENERIC,
                0,
                ctypes.byref(credential_pointer),
            )
        except Exception:
            raise CredentialStoreUnavailable(
                "Credential could not be read from Windows Credential Manager."
            ) from None
        if not found:
            if ctypes.get_last_error() == _ERROR_NOT_FOUND:
                return None
            raise CredentialStoreUnavailable(
                "Credential could not be read from Windows Credential Manager."
            )

        blob = bytearray()
        try:
            credential = credential_pointer.contents
            if (
                not credential.CredentialBlob
                or not 0 < credential.CredentialBlobSize <= _MAX_CREDENTIAL_BLOB_SIZE
            ):
                raise ValueError
            blob = bytearray(credential.CredentialBlobSize)
            buffer = (ctypes.c_ubyte * len(blob)).from_buffer(blob)
            ctypes.memmove(
                ctypes.addressof(buffer),
                credential.CredentialBlob,
                credential.CredentialBlobSize,
            )
            return blob.decode("utf-8")
        except (AttributeError, UnicodeDecodeError, ValueError, OSError):
            raise CredentialStoreUnavailable(
                "Stored credential is invalid or unreadable."
            ) from None
        finally:
            blob[:] = b"\x00" * len(blob)
            self._api.CredFree(credential_pointer)

    def delete(self, target: str) -> bool:
        try:
            deleted = self._api.CredDeleteW(target, _CRED_TYPE_GENERIC, 0)
        except Exception:
            raise CredentialStoreUnavailable(
                "Credential could not be deleted from Windows Credential Manager."
            ) from None
        if deleted:
            return True
        if ctypes.get_last_error() == _ERROR_NOT_FOUND:
            return False
        raise CredentialStoreUnavailable(
            "Credential could not be deleted from Windows Credential Manager."
        )


def store_groq_api_key(
    api_key: str, store: WindowsCredentialStore | None = None
) -> None:
    (store or WindowsCredentialStore()).store(GROQ_CREDENTIAL_TARGET, api_key)


def get_groq_api_key(store: WindowsCredentialStore | None = None) -> str | None:
    return (store or WindowsCredentialStore()).get(GROQ_CREDENTIAL_TARGET)


def delete_groq_api_key(store: WindowsCredentialStore | None = None) -> bool:
    return (store or WindowsCredentialStore()).delete(GROQ_CREDENTIAL_TARGET)
