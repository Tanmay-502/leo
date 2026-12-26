"""In-process approval requests for consequential assistant actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from threading import Event, Lock
from time import monotonic
from typing import Callable

from core.config import (
    DEFAULT_APPROVAL_TIMEOUT_SECONDS,
    MAX_APPROVAL_TIMEOUT_SECONDS,
    settings,
)


@dataclass(frozen=True, repr=False)
class EmailAction:
    recipients: tuple[str, ...]
    subject: str
    body: str


@dataclass(frozen=True, repr=False)
class CalendarEventAction:
    title: str
    start_time: str
    end_time: str
    attendees: tuple[str, ...]


ApprovalAction = EmailAction | CalendarEventAction


@dataclass
class _ApprovalDecision:
    event: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    approved: bool | None = None
    unavailable: bool = False
    expired: bool = False


@dataclass(frozen=True, eq=False)
class ApprovalRequest:
    action: ApprovalAction = field(repr=False)
    timeout_seconds: float = field(
        default=DEFAULT_APPROVAL_TIMEOUT_SECONDS, repr=False
    )
    _decision: _ApprovalDecision = field(default_factory=_ApprovalDecision, repr=False)
    _deadline: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            not isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
            or self.timeout_seconds > MAX_APPROVAL_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"Approval timeout must be greater than 0 and at most "
                f"{MAX_APPROVAL_TIMEOUT_SECONDS} seconds"
            )
        object.__setattr__(self, "_deadline", monotonic() + self.timeout_seconds)

    def resolve(self, approved: bool) -> bool:
        if not isinstance(approved, bool):
            raise TypeError("Approval decision must be a boolean")
        with self._decision.lock:
            if self._decision.event.is_set():
                return False
            if monotonic() >= self._deadline:
                self._decision.expired = True
                self._decision.event.set()
                return False
            self._decision.approved = approved
            self._decision.event.set()
            return True

    def wait(self) -> bool:
        if not self._decision.event.wait(self.remaining_seconds):
            self.expire()
        with self._decision.lock:
            return self._decision.approved is True

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self._deadline - monotonic())

    @property
    def is_resolved(self) -> bool:
        return self._decision.event.is_set()

    def fail(self) -> bool:
        with self._decision.lock:
            if self._decision.event.is_set():
                return False
            self._decision.unavailable = True
            self._decision.event.set()
            return True

    def expire(self) -> bool:
        with self._decision.lock:
            if self._decision.event.is_set():
                return False
            self._decision.expired = True
            self._decision.event.set()
            return True

    @property
    def unavailable(self) -> bool:
        with self._decision.lock:
            return self._decision.unavailable

    @property
    def expired(self) -> bool:
        with self._decision.lock:
            return self._decision.expired


class ApprovalUnavailable(RuntimeError):
    """Raised when no live application approval UI can handle an action."""


class ApprovalTimedOut(ApprovalUnavailable):
    """Raised when the user does not decide before the approval deadline."""


ApprovalHandler = Callable[[ApprovalRequest], None]
_handler_lock = Lock()
_approval_handler: ApprovalHandler | None = None


def register_approval_handler(handler: ApprovalHandler) -> None:
    global _approval_handler
    with _handler_lock:
        if _approval_handler is not None and _approval_handler is not handler:
            raise ApprovalUnavailable("An approval UI is already active.")
        _approval_handler = handler


def unregister_approval_handler(handler: ApprovalHandler) -> None:
    global _approval_handler
    with _handler_lock:
        if _approval_handler is handler:
            _approval_handler = None


def request_approval(
    action: ApprovalAction, timeout_seconds: float | None = None
) -> bool:
    with _handler_lock:
        handler = _approval_handler
    if handler is None:
        raise ApprovalUnavailable("The approval UI is unavailable.")

    timeout = (
        settings.approval_timeout_seconds
        if timeout_seconds is None
        else timeout_seconds
    )
    request = ApprovalRequest(action, timeout)
    try:
        handler(request)
    except Exception:
        request.fail()
        raise ApprovalUnavailable(
            "The approval UI failed; the action was not performed."
        ) from None
    if request.unavailable:
        raise ApprovalUnavailable("The approval UI is unavailable.")
    approved = request.wait()
    if request.expired:
        raise ApprovalTimedOut("Approval timed out; the action was not performed.")
    if request.unavailable:
        raise ApprovalUnavailable("The approval UI is unavailable.")
    return approved
