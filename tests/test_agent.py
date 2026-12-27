from types import SimpleNamespace

import pytest
from httpx import ReadTimeout
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from core import agent
from core import tools as leo_tools
from core.inference import InferenceResponse, ToolCall
from core.inference_errors import (
    InferenceAuthenticationError,
    InferenceConnectionError,
    InferenceInvalidRequestError,
    InferenceRateLimitError,
    InferenceServiceError,
    InferenceTimeoutError,
)
from core.agent import (
    _select_tools,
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


def _build_fake_graph(monkeypatch, responses, registered_tools, tool_loop_limit=4):
    class FakeProvider:
        def __init__(self):
            self.bound_tool_names = []
            self.invocations = 0
            self.requests = []

        def invoke(self, request):
            self.requests.append(request)
            if request.tools:
                self.bound_tool_names.append([item.name for item in request.tools])
            response = responses[self.invocations]
            self.invocations += 1
            if callable(response):
                response = response()
            if isinstance(response, BaseException):
                raise response
            if isinstance(response, InferenceResponse):
                return response
            return InferenceResponse(
                content=response.content,
                tool_calls=[
                    ToolCall(
                        id=call.get("id", ""),
                        name=call.get("name", ""),
                        arguments=call.get("args", {}),
                    )
                    for call in getattr(response, "tool_calls", [])
                ],
                invalid_tool_calls=(
                    ["malformed structured tool call"]
                    if getattr(response, "invalid_tool_calls", [])
                    else []
                ),
            )

    fake_provider = FakeProvider()
    monkeypatch.setattr(agent, "create_inference_provider", lambda: fake_provider)
    monkeypatch.setattr(agent, "get_all_facts", lambda: [])
    monkeypatch.setattr(agent, "record_diagnostic", lambda *args: None)
    monkeypatch.setattr(leo_tools, "ALL_TOOLS", registered_tools)
    monkeypatch.setattr(
        agent,
        "settings",
        SimpleNamespace(
            model="llama3.2",
            ollama_url="http://127.0.0.1:11434",
            ollama_keep_alive="5m",
            history_limit=12,
            tool_loop_limit=tool_loop_limit,
        ),
    )
    return agent.build_leo(), fake_provider


def _tool_call(name, args, call_id="call-1"):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
    )


def test_provider_request_preserves_system_prompt_history_and_saved_facts(monkeypatch):
    graph, fake_provider = _build_fake_graph(
        monkeypatch,
        [AIMessage(content="You prefer green tea.")],
        leo_tools.ALL_TOOLS,
    )
    fact = "The user prefers green tea."
    monkeypatch.setattr(agent, "get_all_facts", lambda: [fact])

    graph.invoke(
        {
            "messages": [
                {"role": "user", "content": "Please remember my tea preference."},
                {"role": "assistant", "content": "I will remember that."},
                {"role": "user", "content": "What tea do I prefer?"},
            ]
        }
    )

    messages = fake_provider.requests[0].messages
    assert messages[0].role == "system"
    assert messages[0].content == f"{agent.SYSTEM_PROMPT} Known facts: {fact}"
    assert [(message.role, message.content) for message in messages[1:]] == [
        ("user", "Please remember my tea preference."),
        ("assistant", "I will remember that."),
        ("user", "What tea do I prefer?"),
    ]
    assert fake_provider.bound_tool_names == []


def test_normal_arithmetic_and_technical_requests_do_not_bind_tools(monkeypatch):
    graph, fake_llm = _build_fake_graph(
        monkeypatch,
        [
            AIMessage(content="Hello!"),
            AIMessage(content="240 minutes."),
            AIMessage(content="Ollama controls model retention."),
            AIMessage(content="Forecasting uses atmospheric data."),
            AIMessage(content="Open Chrome from the Start menu."),
            AIMessage(content="You could schedule a meeting if needed."),
            AIMessage(content="I won't send an email."),
            AIMessage(content="You can check your calendar first."),
            AIMessage(content="A calendar is a scheduling system."),
            AIMessage(content="News reports current events."),
            AIMessage(content="Only check your calendar if you need to."),
            AIMessage(content="Calendar events can be stored in SQLite."),
        ],
        leo_tools.ALL_TOOLS,
    )

    for request in (
        "Hello, are you ready?",
        "What is 35 times 4 plus 100?",
        "Explain what Ollama keep_alive controls.",
        "Explain how weather forecasting works.",
        "How do I open Chrome?",
        "Should I schedule a meeting?",
        "Please don't send an email.",
        "How do I check my calendar?",
        "What is a calendar?",
        "What is news?",
        "Should I check my calendar tomorrow?",
        "Calendar events are stored in SQLite.",
    ):
        result = graph.invoke({"messages": [{"role": "user", "content": request}]})
        assert result["messages"][-1].content

    assert fake_llm.bound_tool_names == []


@pytest.mark.parametrize(
    "prompt",
    [
        "  WHAT ARE MY CALENDAR EVENTS TOMORROW?  ",
        "What are my meetings tomorrow?",
        "What are my calendar events tomorrow?",
        "What's on my calendar tomorrow?",
        "What\u2019s on my calendar tomorrow?",
        "Show me my calendar, please!",
        "Could you check the calendar tomorrow?",
        "Do I have meetings tomorrow?",
        "Are there events on my calendar?",
        "When is my next meeting?",
    ],
)
def test_calendar_lookup_paraphrases_are_normalized(prompt):
    assert [
        item.name for item in _select_tools(prompt, leo_tools.ALL_TOOLS)
    ] == ["check_calendar"]


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("   PLEASE, SEND an email?   ", "send_email"),
        ("  cAn yOu schedule a meeting?  ", "schedule_meeting"),
    ],
)
def test_explicit_action_requests_normalize_whitespace_case_and_punctuation(
    prompt, expected
):
    assert [
        item.name for item in _select_tools(prompt, leo_tools.ALL_TOOLS)
    ] == [expected]


@pytest.mark.parametrize(
    "prompt",
    [
        "What is a calendar?",
        "Should I check my calendar tomorrow?",
        "Explain how calendar event routing works.",
        "Calendar events are stored in SQLite.",
        "What does the calendar tool mean?",
        "What are events in React?",
        "What are the events in React?",
        "Any tips for planning meetings?",
        "Are there events in town?",
        "Do I have event handlers registered?",
    ],
)
def test_ambiguous_calendar_questions_do_not_select_tools(prompt):
    assert _select_tools(prompt, leo_tools.ALL_TOOLS) == []


def test_explicit_weather_request_exposes_only_weather_tool(monkeypatch):
    @tool
    def get_weather(city: str) -> str:
        """Get current weather for a city."""
        raise AssertionError("The model's final answer should not execute the tool.")

    @tool
    def get_news(topic: str = "general") -> str:
        """Get current headlines."""
        raise AssertionError("An unrelated tool must not be exposed.")

    graph, fake_llm = _build_fake_graph(
        monkeypatch,
        [AIMessage(content="I can check the weather in London.")],
        [get_weather, get_news],
    )

    graph.invoke({
        "messages": [{"role": "user", "content": "What is the weather in London?"}]
    })

    assert fake_llm.bound_tool_names == [["get_weather"]]


def test_explicit_calendar_lookup_binds_only_check_calendar(monkeypatch):
    calls = []

    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        calls.append(time_range)
        return "No meetings tomorrow."

    @tool
    def get_weather(city: str) -> str:
        """Get current weather for a city."""
        raise AssertionError("An unrelated tool must not be exposed or invoked.")

    graph, fake_llm = _build_fake_graph(
        monkeypatch,
        [
            _tool_call("check_calendar", {"time_range": "tomorrow"}),
            AIMessage(content="No meetings tomorrow."),
        ],
        [check_calendar, get_weather],
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events for tomorrow."}]
    })

    assert calls == ["tomorrow"]
    assert fake_llm.requests[0].messages[-1].role == "user"
    assert fake_llm.requests[0].messages[-1].content == (
        "Find my calendar events for tomorrow."
    )
    assert [item.name for item in fake_llm.requests[0].tools] == ["check_calendar"]
    assert fake_llm.requests[0].temperature == 0.0
    assert fake_llm.requests[0].max_output_tokens == 150
    assert fake_llm.bound_tool_names
    assert all(names == ["check_calendar"] for names in fake_llm.bound_tool_names)
    assert result["messages"][-1].content == "No meetings tomorrow."


@pytest.mark.parametrize(
    "name,args",
    [
        ("get_weather", {"city": "London"}),
        ("not_registered", {"time_range": "tomorrow"}),
    ],
)
def test_unselected_or_invented_tool_calls_are_rejected(monkeypatch, name, args):
    calls = []

    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        calls.append(time_range)
        return "No meetings."

    graph, _ = _build_fake_graph(
        monkeypatch,
        [_tool_call(name, args)],
        [check_calendar],
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events for tomorrow."}]
    })

    assert calls == []
    assert "couldn't safely use" in result["messages"][-1].content


@pytest.mark.parametrize(
    "content",
    [
        '{"name":"check_calendar","parameters":{"time_range":"tomorrow"}}',
        '```json\n{"name":"check_calendar","parameters":{"time_range":"tomorrow"}}\n```',
        'Tool call: {"name":"check_calendar","parameters":{"time_range":"tomorrow"}}',
        'Here is the output: {"name":"check_calendar","parameters":{"time_range":"tomorrow"}}',
        (
            'Function call: {"type":"function","function":'
            '{"name":"check_calendar","arguments":"{\\"time_range\\":\\"tomorrow\\"}"}}'
        ),
        '{"tool_name":"check_calendar","input":{"time_range":"tomorrow"}}',
        (
            '```json\n{"tool_calls":[{"type":"function","function":'
            '{"name":"check_calendar","arguments":{"time_range":"tomorrow"}}}]}\n```'
        ),
        '{"name":"check_calendar","parameters":}',
        'Tool call: {"function":{"name":"check_calendar","arguments":}}',
        'Tool call: ```json\n{"name":"check_calendar","parameters":}\n```',
    ],
)
def test_plain_text_pseudo_tool_json_never_invokes_a_tool(monkeypatch, content):
    calls = []

    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        calls.append(time_range)
        return "No meetings."

    graph, _ = _build_fake_graph(
        monkeypatch,
        [AIMessage(content=content)],
        [check_calendar],
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "What is 3 times 4?"}]
    })

    assert calls == []
    assert "couldn't safely interpret" in result["messages"][-1].content
    assert "couldn't safely interpret" in clean_response(content)


def test_natural_language_json_example_is_preserved(monkeypatch):
    example = (
        'A tool-call object may look like {"name":"check_calendar",'
        '"parameters":{"time_range":"tomorrow"}}; this is only a JSON example.'
    )
    graph, fake_llm = _build_fake_graph(
        monkeypatch,
        [AIMessage(content=example)],
        leo_tools.ALL_TOOLS,
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Explain a tool-call JSON example."}]
    })

    assert fake_llm.bound_tool_names == []
    assert result["messages"][-1].content == example
    assert clean_response(example) == example


def test_invalid_tool_arguments_are_rejected_before_invocation(monkeypatch):
    calls = []

    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        calls.append(time_range)
        return "No meetings."

    graph, _ = _build_fake_graph(
        monkeypatch,
        [_tool_call("check_calendar", {"time_range": "tomorrow", "extra": "bad"})],
        [check_calendar],
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events for tomorrow."}]
    })

    assert calls == []
    assert "couldn't safely use" in result["messages"][-1].content


def test_missing_required_tool_arguments_are_rejected(monkeypatch):
    calls = []

    @tool
    def schedule_meeting(title: str, start_time: str) -> str:
        """Create a calendar event after approval."""
        calls.append((title, start_time))
        return "Scheduled."

    graph, _ = _build_fake_graph(
        monkeypatch,
        [_tool_call("schedule_meeting", {"title": "Planning"})],
        [schedule_meeting],
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Schedule a meeting tomorrow."}]
    })

    assert calls == []
    assert "couldn't safely use" in result["messages"][-1].content


@pytest.mark.parametrize("limit", [1, 4, 10])
def test_tool_loop_stops_at_configured_execution_limit(monkeypatch, limit):
    calls = []

    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        calls.append(time_range)
        return "No meetings."

    graph, _ = _build_fake_graph(
        monkeypatch,
        [
            _tool_call("check_calendar", {"time_range": "tomorrow"}, f"call-{index}")
            for index in range(1, limit + 2)
        ],
        [check_calendar],
        tool_loop_limit=limit,
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events for tomorrow."}],
        "tool_iterations": 0,
    })

    assert calls == ["tomorrow"] * limit
    assert "exceeded the configured tool-call limit" in result["messages"][-1].content
    assert len(calls) <= limit


@pytest.mark.parametrize("initial_iterations", [-1, -100, 2, 1_000_000])
def test_invalid_initial_tool_iteration_state_stops_before_tool_execution(
    monkeypatch, initial_iterations
):
    calls = []

    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        calls.append(time_range)
        return "No meetings."

    graph, fake_llm = _build_fake_graph(
        monkeypatch,
        [_tool_call("check_calendar", {"time_range": "tomorrow"})],
        [check_calendar],
        tool_loop_limit=1,
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events tomorrow."}],
        "tool_iterations": initial_iterations,
    })

    assert fake_llm.invocations == 0
    assert calls == []
    assert "invalid tool-call state" in result["messages"][-1].content


def test_build_rejects_invalid_programmatic_tool_loop_limit(monkeypatch):
    monkeypatch.setattr(
        agent,
        "settings",
        SimpleNamespace(tool_loop_limit=1_000_000),
    )

    with pytest.raises(ValueError, match="LEO_TOOL_LOOP_LIMIT.*1 and 10"):
        agent.build_leo()


def test_runtime_guard_rejects_oversized_limit_before_model_invocation(monkeypatch):
    graph, fake_llm = _build_fake_graph(
        monkeypatch,
        [AIMessage(content="This should not be requested.")],
        leo_tools.ALL_TOOLS,
    )
    agent.settings.tool_loop_limit = 1_000_000

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events tomorrow."}]
    })

    assert fake_llm.invocations == 0
    assert "LEO_TOOL_LOOP_LIMIT" in result["messages"][-1].content


def test_runtime_guard_stops_tool_if_limit_becomes_invalid(monkeypatch):
    calls = []

    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        calls.append(time_range)
        return "No meetings."

    def emit_call_after_invalidating_setting():
        agent.settings.tool_loop_limit = 11
        return _tool_call("check_calendar", {"time_range": "tomorrow"})

    graph, _ = _build_fake_graph(
        monkeypatch,
        [emit_call_after_invalidating_setting],
        [check_calendar],
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events tomorrow."}]
    })

    assert calls == []
    assert "LEO_TOOL_LOOP_LIMIT" in result["messages"][-1].content


def test_model_and_tool_errors_return_safe_graph_responses(monkeypatch):
    @tool
    def check_calendar(time_range: str = "today") -> str:
        """Check calendar for today, tomorrow, or this week."""
        raise RuntimeError("simulated tool failure")

    graph, _ = _build_fake_graph(
        monkeypatch,
        [
            _tool_call("check_calendar", {"time_range": "tomorrow"}),
            OSError("connection refused"),
        ],
        [check_calendar],
    )

    result = graph.invoke({
        "messages": [{"role": "user", "content": "Find my calendar events for tomorrow."}]
    })

    assert any(message.type == "tool" for message in result["messages"])
    assert "Cannot connect to Ollama" in result["messages"][-1].content


def test_provider_timeout_uses_existing_safe_error_path(monkeypatch):
    graph, fake_provider = _build_fake_graph(
        monkeypatch,
        [ReadTimeout("request timed out")],
        leo_tools.ALL_TOOLS,
    )

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Explain a local setting."}]}
    )

    assert fake_provider.bound_tool_names == []
    assert "Leo couldn't complete the request." in result["messages"][-1].content
    assert "request timed out" not in result["messages"][-1].content


@pytest.mark.parametrize(
    ("error_type", "safe_message"),
    [
        (InferenceTimeoutError, "Groq request timed out"),
        (InferenceConnectionError, "couldn't connect to Groq"),
        (InferenceAuthenticationError, "Windows Credential Manager"),
        (InferenceRateLimitError, "rate limit or quota"),
        (InferenceInvalidRequestError, "LEO_GROQ_MODEL"),
        (InferenceServiceError, "No automatic retry or provider fallback"),
    ],
)
def test_normalized_groq_errors_are_actionable_without_raw_details(
    monkeypatch, error_type, safe_message
):
    secret = "synthetic-provider-secret"
    failure = error_type("groq", f"unsafe provider detail {secret}")
    graph, _ = _build_fake_graph(
        monkeypatch,
        [failure],
        leo_tools.ALL_TOOLS,
    )
    diagnostics = []
    monkeypatch.setattr(
        agent,
        "record_diagnostic",
        lambda context, exc: diagnostics.append((context, str(exc))),
    )

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Explain a local setting."}]}
    )

    response = result["messages"][-1].content
    assert safe_message in response
    assert secret not in response
    assert diagnostics
    assert all(secret not in detail for _, detail in diagnostics)


def test_cloud_provider_initialization_does_not_log_or_expose_secrets(
    monkeypatch,
):
    from core import credentials

    secret = "test-secret-not-for-logs"
    diagnostics = []
    settings = SimpleNamespace(
        inference_provider="groq",
        cloud_enabled=True,
        tool_loop_limit=4,
    )
    monkeypatch.setattr(agent, "settings", settings)
    monkeypatch.setattr("core.config.settings", settings)
    monkeypatch.setattr(
        agent,
        "record_diagnostic",
        lambda context, exc: diagnostics.append((context, str(exc))),
    )

    monkeypatch.setattr(
        credentials,
        "get_groq_api_key",
        lambda: pytest.fail("Groq factory must not read credentials before H3.3"),
    )

    with pytest.raises(RuntimeError) as raised:
        agent.build_leo()

    assert "H3.3" in str(raised.value)
    assert secret not in str(raised.value)
    assert all(secret not in message for _, message in diagnostics)
