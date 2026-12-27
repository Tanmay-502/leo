"""Safe provider-neutral inference failures."""

from __future__ import annotations


class InferenceError(RuntimeError):
    """Base error whose message is safe for local diagnostics."""

    def __init__(self, provider: str, message: str) -> None:
        self.provider = provider
        super().__init__(message)


class InferenceTimeoutError(InferenceError):
    """The provider did not respond before the configured timeout."""


class InferenceConnectionError(InferenceError):
    """The provider could not be reached."""


class InferenceAuthenticationError(InferenceError):
    """The provider rejected authentication or permission."""


class InferenceRateLimitError(InferenceError):
    """The provider refused the request due to a rate or quota limit."""


class InferenceInvalidRequestError(InferenceError):
    """The provider rejected the request or configured model."""


class InferenceServiceError(InferenceError):
    """The provider failed to process the request."""
