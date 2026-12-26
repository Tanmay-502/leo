import base64
import queue
import threading
from email import message_from_bytes
from email.policy import default

import pytest

from core import approval
from core import tools
from core.approval import (
    ApprovalRequest,
    ApprovalTimedOut,
    ApprovalUnavailable,
    CalendarEventAction,
    EmailAction,
    register_approval_handler,
    request_approval,
    unregister_approval_handler,
)
from core.ui import LeoDesktopApp


@pytest.fixture
def approval_handler():
    installed = []

    def register(handler):
        register_approval_handler(handler)
        installed.append(handler)

    yield register

    for handler in installed:
        unregister_approval_handler(handler)


class FakeGmail:
    def __init__(self):
        self.sent = None

    def users(self):
        return self

    def messages(self):
        return self

    def send(self, userId, body):
        self.sent = body
        return self

    def execute(self):
        return {}


class FakeCalendar:
    def __init__(self, result=None):
        self.body = None
        self.result = result or {"items": []}

    def events(self):
        return self

    def list(self, **kwargs):
        return self

    def insert(self, calendarId, body):
        self.body = body
        return self

    def execute(self):
        return self.result if self.body is not None else {"items": []}


def test_approved_email_uses_the_exact_approved_arguments(
    monkeypatch, approval_handler
):
    gmail = FakeGmail()
    monkeypatch.setattr(tools, "build", lambda *args, **kwargs: gmail)
    monkeypatch.setattr(tools, "get_google_credentials", lambda: object())
    requests = []

    def confirm(request):
        requests.append(request)
        assert request.action == EmailAction(
            ("person@example.com",), "Exact subject", "Exact message body"
        )
        request.resolve(True)
        return request.wait()

    approval_handler(confirm)
    result = tools.send_email.invoke({
        "to": " person@example.com ",
        "subject": "Exact subject",
        "body": "Exact message body",
    })

    assert result.startswith("Email sent to person@example.com")
    raw = base64.urlsafe_b64decode(gmail.sent["raw"])
    message = message_from_bytes(raw, policy=default)
    assert message["To"] == "person@example.com"
    assert message["Subject"] == "Exact subject"
    assert message.get_content() == "Exact message body"
    assert requests[0].resolve(False) is False


def test_prior_email_approval_does_not_authorize_a_different_action(
    monkeypatch, approval_handler
):
    gmail = FakeGmail()
    monkeypatch.setattr(tools, "build", lambda *args, **kwargs: gmail)
    monkeypatch.setattr(tools, "get_google_credentials", lambda: object())
    requests = []

    def confirm_only_first(request):
        requests.append(request)
        request.resolve(request.action.body == "Approved body")
        return request.wait()

    approval_handler(confirm_only_first)
    approved_result = tools.send_email.invoke({
        "to": "person@example.com",
        "subject": "Subject",
        "body": "Approved body",
    })
    declined_result = tools.send_email.invoke({
        "to": "person@example.com",
        "subject": "Subject",
        "body": "Changed body",
    })

    assert approved_result.startswith("Email sent")
    assert "was not sent" in declined_result
    assert requests[0] is not requests[1]
    assert requests[0].resolve(False) is False
    assert requests[1].resolve(True) is False


@pytest.mark.parametrize("decision", [False, None])
def test_email_decline_or_missing_ui_never_sends(
    monkeypatch, approval_handler, decision
):
    def unexpected_build(*args, **kwargs):
        raise AssertionError("Gmail must not be called without approval")

    monkeypatch.setattr(tools, "build", unexpected_build)
    monkeypatch.setattr(tools, "get_google_credentials", lambda: object())
    if decision is False:
        def decline(request):
            request.resolve(False)
            return request.wait()

        approval_handler(decline)

    result = tools.send_email.invoke({
        "to": "person@example.com",
        "subject": "Subject",
        "body": "Message",
    })

    assert "was not sent" in result
    assert ("declined" if decision is False else "unavailable") in result


def test_email_fails_closed_when_approval_handler_errors(
    monkeypatch, approval_handler
):
    def unexpected_build(*args, **kwargs):
        raise AssertionError("Gmail must not be called when approval fails")

    def broken_handler(request):
        raise RuntimeError("UI failure")

    monkeypatch.setattr(tools, "build", unexpected_build)
    approval_handler(broken_handler)

    result = tools.send_email.invoke({
        "to": "person@example.com",
        "subject": "Subject",
        "body": "Message",
    })

    assert "approval UI is unavailable" in result


def test_approval_timeout_rejects_and_late_approval_is_ignored(approval_handler):
    pending = []
    action = EmailAction(("person@example.com",), "Subject", "Message")
    approval_handler(pending.append)

    with pytest.raises(ApprovalTimedOut):
        request_approval(action, timeout_seconds=0.02)

    assert pending[0].expired
    assert pending[0].wait() is False
    assert pending[0].resolve(True) is False
    assert pending[0].wait() is False


def test_timed_out_email_never_reaches_gmail(
    monkeypatch, approval_handler
):
    pending = []

    def unexpected_build(*args, **kwargs):
        raise AssertionError("Gmail must not be called after approval timeout")

    monkeypatch.setattr(tools, "build", unexpected_build)
    monkeypatch.setattr(tools, "get_google_credentials", lambda: object())
    monkeypatch.setattr(
        tools,
        "request_approval",
        lambda action: approval.request_approval(action, timeout_seconds=0.02),
    )
    approval_handler(pending.append)

    result = tools.send_email.invoke({
        "to": "person@example.com",
        "subject": "Subject",
        "body": "Message",
    })

    assert "approval timed out" in result
    assert pending[0].resolve(True) is False


def test_shutdown_cancels_pending_approval_and_unblocks_worker(approval_handler):
    class FakeRoot:
        def after_cancel(self, after_id):
            pass

        def destroy(self):
            pass

    app = LeoDesktopApp.__new__(LeoDesktopApp)
    app.events = queue.Queue()
    app.stop_event = threading.Event()
    app._approval_lock = threading.Lock()
    app._pending_approvals = set()
    app._poll_after_id = None
    app._orb_after_id = None
    app._approval_handler = app._request_approval
    app.root = FakeRoot()

    outcome = []

    def request_in_worker():
        try:
            request_approval(
                EmailAction(("person@example.com",), "Subject", "Message"),
                timeout_seconds=5,
            )
        except Exception as exc:
            outcome.append(exc)

    approval_handler(app._approval_handler)
    worker = threading.Thread(target=request_in_worker)
    worker.start()
    event = app.events.get(timeout=1)
    app.shutdown()
    worker.join(timeout=1)

    assert event.kind == "approval_request"
    assert not worker.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], ApprovalUnavailable)
    assert event.value.unavailable


def test_approved_calendar_creation_uses_the_approved_arguments(
    monkeypatch, approval_handler
):
    calendar = FakeCalendar({"htmlLink": "https://calendar.example/event"})
    monkeypatch.setattr(tools, "build", lambda *args, **kwargs: calendar)
    monkeypatch.setattr(tools, "get_google_credentials", lambda: object())
    approved = []

    def confirm(request):
        approved.append(request)
        assert request.action == CalendarEventAction(
            "Planning",
            "2026-12-27T14:00:00+05:30",
            "2026-12-27T15:00:00+05:30",
            ("person@example.com",),
        )
        request.resolve(True)
        return request.wait()

    approval_handler(confirm)
    result = tools.schedule_meeting.invoke({
        "title": " Planning ",
        "start_time": "2026-12-27T14:00:00+05:30",
        "attendees": " person@example.com ",
        "duration_minutes": 60,
    })

    assert "scheduled successfully" in result
    assert calendar.body == {
        "summary": approved[0].action.title,
        "start": {"dateTime": approved[0].action.start_time},
        "end": {"dateTime": approved[0].action.end_time},
        "attendees": [{"email": email} for email in approved[0].action.attendees],
    }


@pytest.mark.parametrize("decision", [False, None])
def test_calendar_decline_or_missing_ui_never_creates_event(
    monkeypatch, approval_handler, decision
):
    def unexpected_build(*args, **kwargs):
        raise AssertionError("Calendar must not be called without approval")

    monkeypatch.setattr(tools, "build", unexpected_build)
    monkeypatch.setattr(tools, "get_google_credentials", lambda: object())
    if decision is False:
        def decline(request):
            request.resolve(False)
            return request.wait()

        approval_handler(decline)

    result = tools.schedule_meeting.invoke({
        "title": "Planning",
        "start_time": "2026-12-27T14:00:00+05:30",
    })

    assert "was not created" in result
    assert ("declined" if decision is False else "unavailable") in result


def test_read_only_google_tools_do_not_request_approval(
    monkeypatch, approval_handler
):
    class ReadOnlyCalendar:
        def events(self):
            return self

        def list(self, **kwargs):
            return self

        def execute(self):
            return {"items": []}

    class ReadOnlyGmail:
        def users(self):
            return self

        def messages(self):
            return self

        def list(self, **kwargs):
            return self

        def execute(self):
            return {"messages": []}

    def unexpected_approval(request):
        raise AssertionError("Read-only tools must not prompt for approval")

    approval_handler(unexpected_approval)
    monkeypatch.setattr(
        tools,
        "build",
        lambda api, version, **kwargs: (
            ReadOnlyCalendar() if api == "calendar" else ReadOnlyGmail()
        ),
    )
    monkeypatch.setattr(tools, "get_google_credentials", lambda: object())

    assert "No meetings" in tools.check_calendar.invoke({})
    assert tools.fetch_unread_emails.invoke({}) == "No unread emails."


def test_approval_request_is_single_use_and_bound_to_immutable_action():
    request = ApprovalRequest(
        EmailAction(("person@example.com",), "Subject", "Body")
    )

    assert repr(request) == "ApprovalRequest()"
    assert request.resolve(True)
    assert request.wait() is True
    assert request.resolve(False) is False
    with pytest.raises(AttributeError):
        request.action.subject = "Changed subject"

    changed_action = ApprovalRequest(
        EmailAction(("person@example.com",), "Changed subject", "Body")
    )
    assert changed_action.resolve(False)
    assert changed_action.wait() is False
