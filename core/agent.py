"""Leo's bounded LangGraph/Ollama conversation engine."""

from __future__ import annotations

import json
import os
import re
import traceback
from pathlib import Path
from typing import Any

from core.config import MAX_TOOL_LOOP_LIMIT, settings
from core.inference import (
    ChatMessage,
    InferenceRequest,
    InferenceResponse,
    ToolCall,
    ToolDefinition,
)
from core.inference_errors import (
    InferenceAuthenticationError,
    InferenceConnectionError,
    InferenceError,
    InferenceInvalidRequestError,
    InferenceRateLimitError,
    InferenceServiceError,
    InferenceTimeoutError,
)
from core.memory import get_all_facts, init_db, save_fact, save_message, load_recent_history
from core.providers import create_inference_provider

SYSTEM_PROMPT = (
    "You are Leo, a concise personal voice assistant. Answer ordinary questions "
    "directly. Use a registered tool only for an explicit supported lookup or action; "
    "never invent tool names or print tool-call JSON. Never invent live data or claim "
    "a failed action succeeded. Keep replies to 1-3 sentences unless asked for detail."
)
SIMPLE_GREETINGS = ("hello", "hi", "hey", "how are you", "good morning", "good evening")
REMEMBER_TRIGGERS = ("remember that ", "remember ", "please remember that ", "please remember ")
APOSTROPHE_TRANSLATION = str.maketrans({chr(0x2019): "'", chr(0x2018): "'"})
TOOL_JSON_ARGUMENT_KEYS = {"args", "arguments", "parameters", "input"}
TOOL_JSON_NAME_MARKER = re.compile(
    r'"(?:name|tool|tool_name|tool_call|tool_calls|function|function_call)"\s*:',
    re.IGNORECASE,
)
TOOL_JSON_ARGUMENT_MARKER = re.compile(
    r'"(?:args|arguments|parameters|input)"\s*:', re.IGNORECASE
)
TOOL_JSON_EXAMPLE_CONTEXT = re.compile(
    r"\b(example|for example|such as|e\.g\.|looks like|schema|shape)\b",
    re.IGNORECASE,
)
TOOL_JSON_INTRO = re.compile(
    r"^(?:sure[,! ]*)?(?:(?:here(?: is|'s)\s+)?(?:(?:the|a)\s+)?"
    r"(?:tool|function)(?:[- ]call)(?: is)?|(?:tool|function)[-_ ]call|"
    r"call(?:ing)?(?: (?:the|this))? (?:tool|function)|"
    r"calling(?: the)?(?:\s+[\w.-]+){0,4}|"
    r"i(?:'ll| will| should| am going to) call|use (?:the )?tool|"
    r"let me (?:call|use|invoke)\b.*|"
    r"(?:here(?: is|'s)\s+)?(?:(?:the|a)\s+)?call|"
    r"(?:here(?: is|'s)\s+)?(?:(?:the|a)\s+)?(?:tool )?output|"
    r"(?:here(?: is|'s)\s+)?(?:(?:the|a)\s+)?(?:tool )?result|"
    r"i(?:'ll| will| should| am going to) (?:call|use|invoke)(?: the)? "
    r"(?:tool|function))\s*[:.!-]*$",
    re.IGNORECASE,
)
TOOL_JSON_FALLBACK = (
    "Leo couldn't safely interpret that tool request. Please rephrase."
)


def _valid_tool_loop_limit(value: Any) -> bool:
    return type(value) is int and 1 <= value <= MAX_TOOL_LOOP_LIMIT


def _valid_tool_iteration_count(value: Any, limit: int) -> bool:
    return type(value) is int and 0 <= value <= limit


def _tool_loop_limit_error() -> str:
    return (
        "Leo's tool-call limit is invalid. Set LEO_TOOL_LOOP_LIMIT to an integer "
        f"between 1 and {MAX_TOOL_LOOP_LIMIT}."
    )


def _tool_loop_state_error() -> str:
    return "Leo stopped because the request has an invalid tool-call state."


def _message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            item.get("text", "") for item in content if isinstance(item, dict)
        )
    return str(content or "")


def _last_user_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        role = getattr(message, "type", None)
        if role is None and isinstance(message, dict):
            role = message.get("role")
        if role in {"human", "user"}:
            return _message_text(message)
    return ""


def _is_action_request(text: str, verbs: tuple[str, ...]) -> bool:
    text = text.strip().lower().translate(APOSTROPHE_TRANSLATION)
    prefix = (
        r"^(?:(?:please|kindly)[\s,]+|"
        r"(?:(?:can|could|would)\s+you[\s,]+(?:please[\s,]+)?|"
        r"i (?:want|need) you to\s+))?"
    )
    return re.match(prefix + r"(?:" + "|".join(verbs) + r")\b", text) is not None


def _select_tools(user_text: str, available_tools: list[Any]) -> list[Any]:
    """Select only tools explicitly requested by a deterministic intent rule."""
    text = user_text.strip().lower().translate(APOSTROPHE_TRANSLATION)
    if re.search(
        r"\b(explain|define|how (?:do|can|should) i|what does .+ mean|"
        r"should i|should we|don't|do not|never)\b",
        text,
    ):
        return []
    selected: set[str] = set()

    if (
        re.search(r"\b(daily summary|daily briefing|morning briefing)\b", text)
        and re.search(r"\b(get|show|give|provide|run|need|today)\b", text)
    ):
        selected.add("daily_summary")
    elif (
        _is_action_request(text, ("schedule", "create", "book", "add"))
        and re.search(r"\b(meeting|event|appointment|calendar)\b", text)
    ):
        selected.add("schedule_meeting")
    elif _is_action_request(text, ("send",)) and re.search(
        r"\b(email|e-mail)\b", text
    ):
        selected.add("send_email")
    elif (
        re.search(
            r"\b(check|show|list|find|look at)\s+"
            r"(?:(?:me|my|the)\s+)?(?:my\s+)?"
            r"(?:calendar|meetings?|appointments?|events?)\b",
            text,
        )
        or re.search(r"\bwhat(?:'s| is) on (?:my\s+)?calendar\b", text)
        or re.search(
            r"\bwhat\s+(?:are|is)\s+(?:my\s+(?:calendar\s+)?|(?:the\s+)?calendar\s+)"
            r"(?:events?|meetings?|appointments?)\b",
            text,
        )
        or re.search(r"\bwhat do i have on (?:my\s+)?calendar\b", text)
        or re.search(
            r"\bwhat\s+(?:are|is)\b.*\b(?:on|in)\s+(?:my\s+)?calendar\b",
            text,
        )
        or re.search(
            r"\bdo i have\s+(?:any\s+)?(?:meetings?|events?|appointments?)"
            r"(?:\s+(?:today|tomorrow|tonight|this week|next week))?[?.!,]*$",
            text,
        )
        or re.search(
            r"\b(?:are there|any)\b.*\b(?:on|in)\s+(?:my\s+)?calendar\b",
            text,
        )
        or re.search(
            r"\bwhen is\s+(?:my\s+)?(?:next|upcoming)\s+"
            r"(?:meeting|event|appointment)\b",
            text,
        )
        or re.search(r"\bam i free\b", text)
    ):
        selected.add("check_calendar")

    if (
        re.search(r"\b(weather|forecast|temperature|wind conditions)\b", text)
        and re.search(r"\b(in|for)\s+[a-z][a-z -]*", text)
        and re.search(r"\b(what|get|check|show|current|today|forecast)\b", text)
    ):
        selected.add("get_weather")
    if re.search(r"\b(news|headlines)\b", text) and re.search(
        r"\b(latest|current|today|get|check|show|fetch)\b", text
    ):
        selected.add("get_news")
    if _is_action_request(text, ("search", "look")) and re.search(
        r"\b(web|online|internet)\b", text
    ):
        selected.add("web_search")
    if re.search(r"\b(unread emails?|unread mails?|inbox)\b", text) and re.search(
        r"\b(check|show|list|read|summari[sz]e|fetch)\b", text
    ):
        selected.add("fetch_unread_emails")
    if _is_action_request(text, ("open", "launch", "start")) and re.search(
        r"\b(chrome|notepad|calculator|vs code|vscode|explorer)\b", text
    ):
        selected.add("open_app")
    if _is_action_request(text, ("clear", "delete", "erase")) and re.search(
        r"\b(conversation history|chat history)\b", text
    ):
        selected.add("clear_conversation_history")
    if _is_action_request(text, ("forget", "delete")) and re.search(
        r"\b(memory|memories|fact)\b", text
    ):
        selected.add("forget_memory")
    if re.search(r"\b(list|show|what are|what do you remember)\b", text) and re.search(
        r"\b(memories|remembered facts|about me)\b", text
    ):
        selected.add("list_memories")
    if _is_action_request(text, ("remember", "save")) and re.search(
        r"\b(that|this|fact|preference)\b", text
    ):
        selected.add("remember_fact")

    return [tool for tool in available_tools if tool.name in selected]


def _invalid_tool_call_reason(
    response: Any, selected_tools: list[Any]
) -> str | None:
    calls = getattr(response, "tool_calls", []) or []
    invalid_calls = getattr(response, "invalid_tool_calls", []) or []
    if invalid_calls:
        return "malformed tool-call metadata"
    if not calls:
        return None

    tools_by_name = {tool.name: tool for tool in selected_tools}
    call_ids: set[str] = set()
    for call in calls:
        if not isinstance(call, dict):
            return "malformed tool-call metadata"
        tool = tools_by_name.get(call.get("name"))
        args = call.get("args")
        call_id = call.get("id")
        if (
            tool is None
            or not isinstance(args, dict)
            or not isinstance(call_id, str)
            or not call_id
            or call_id in call_ids
        ):
            return "unregistered tool or malformed arguments"
        call_ids.add(call_id)
        try:
            schema = tool.get_input_schema()
            fields = getattr(schema, "model_fields", None)
            if fields is None or set(args) - set(fields):
                return "arguments do not match the registered tool schema"
            schema.model_validate(args)
        except Exception:
            return "arguments do not match the registered tool schema"
    return None


def _is_tool_call_json(value: Any) -> bool:
    if isinstance(value, list):
        return bool(value) and all(_is_tool_call_json(item) for item in value)
    if not isinstance(value, dict):
        return False
    if (
        (
            isinstance(value.get("name"), str)
            or isinstance(value.get("tool"), str)
            or isinstance(value.get("tool_name"), str)
            or isinstance(value.get("function_name"), str)
        )
        and TOOL_JSON_ARGUMENT_KEYS.intersection(value)
    ):
        return True
    function = value.get("function")
    if isinstance(function, dict) and _is_tool_call_json(function):
        return True
    if isinstance(function, str) and TOOL_JSON_ARGUMENT_KEYS.intersection(value):
        return True
    for key in ("call", "calls", "function_call", "tool_call", "tool_calls"):
        nested = value.get(key)
        if isinstance(nested, (dict, list)) and _is_tool_call_json(nested):
            return True
    return False


def _tool_json_spans(text: str) -> list[tuple[int, int]]:
    decoder = json.JSONDecoder()
    spans = []
    position = 0
    while position < len(text):
        starts = [
            index for index in (text.find("{", position), text.find("[", position))
            if index >= 0
        ]
        if not starts:
            break
        start = min(starts)
        try:
            value, length = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            position = start + 1
            continue
        end = start + length
        if _is_tool_call_json(value):
            spans.append((start, end))
            position = end
        else:
            position = start + 1
    return spans


def _has_tool_json_example_context(text: str, start: int, end: int) -> bool:
    context = text[max(0, start - 100):min(len(text), end + 100)]
    return TOOL_JSON_EXAMPLE_CONTEXT.search(context) is not None


def _has_malformed_tool_json(text: str) -> bool:
    candidate = re.sub(
        r"```(?:json|jsonc|javascript)?", "", text, flags=re.IGNORECASE
    ).strip()
    if (
        not TOOL_JSON_NAME_MARKER.search(candidate)
        or not TOOL_JSON_ARGUMENT_MARKER.search(candidate)
        or TOOL_JSON_EXAMPLE_CONTEXT.search(candidate)
    ):
        return False
    if candidate.startswith(("{", "[")):
        return True
    opening = candidate.find("{")
    if opening < 0:
        return False
    prefix = candidate[:opening].strip().strip("`").rstrip(":")
    return bool(TOOL_JSON_INTRO.fullmatch(prefix))


def _sanitize_tool_json_response(content: Any) -> str:
    if not isinstance(content, str):
        content = str(content or "")
    text = content.strip()
    spans = [
        span for span in _tool_json_spans(text)
        if not _has_tool_json_example_context(text, *span)
    ]
    if not spans:
        if _has_malformed_tool_json(text):
            return TOOL_JSON_FALLBACK
        return text

    remainder = text
    for start, end in reversed(spans):
        remainder = remainder[:start] + " " + remainder[end:]
    remainder = re.sub(r"```(?:json|jsonc|javascript)?", "", remainder, flags=re.IGNORECASE)
    remainder = re.sub(r"\s+", " ", remainder).strip(" \t\r\n`.,;:!?-")
    if not remainder or TOOL_JSON_INTRO.fullmatch(remainder):
        return TOOL_JSON_FALLBACK
    return remainder


def _inference_messages(messages: list[Any]) -> list[ChatMessage]:
    role_map = {
        "system": "system",
        "human": "user",
        "user": "user",
        "ai": "assistant",
        "assistant": "assistant",
        "tool": "tool",
    }
    converted = []
    for message in messages:
        role = getattr(message, "type", None)
        if role is None and isinstance(message, dict):
            role = message.get("role")
        normalized_role = role_map.get(role)
        if normalized_role is None:
            raise ValueError("Unsupported conversation message role")

        raw_calls = getattr(message, "tool_calls", None)
        if raw_calls is None and isinstance(message, dict):
            raw_calls = message.get("tool_calls", ())
        calls = []
        for call in raw_calls or ():
            if (
                isinstance(call, dict)
                and isinstance(call.get("name"), str)
                and isinstance(call.get("id"), str)
                and isinstance(call.get("args"), dict)
            ):
                calls.append(
                    ToolCall(
                        id=call["id"],
                        name=call["name"],
                        arguments=call["args"],
                    )
                )

        tool_call_id = getattr(message, "tool_call_id", None)
        if tool_call_id is None and isinstance(message, dict):
            tool_call_id = message.get("tool_call_id")
        name = getattr(message, "name", None)
        if name is None and isinstance(message, dict):
            name = message.get("name")
        converted.append(
            ChatMessage(
                role=normalized_role,
                content=_message_text(message),
                tool_calls=calls,
                tool_call_id=tool_call_id if isinstance(tool_call_id, str) else None,
                name=name if isinstance(name, str) else None,
            )
        )
    return converted


def _tool_definitions(tools: list[Any]) -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name=tool.name,
            description=tool.description or "",
            json_schema=tool.get_input_schema().model_json_schema(),
        )
        for tool in tools
    ]


def _ai_message(response: InferenceResponse) -> Any:
    from langchain_core.messages import AIMessage

    return AIMessage(
        content=response.content,
        tool_calls=[
            {
                "name": call.name,
                "args": dict(call.arguments),
                "id": call.id,
            }
            for call in response.tool_calls
        ],
    )


def record_diagnostic(context: str, exc: BaseException) -> None:
    """Write local diagnostics without exposing credentials or environment values."""
    path = Path(os.getenv("LEO_LOG_PATH", "leo.log")).expanduser()
    try:
        with path.open("a", encoding="utf-8") as log:
            log.write(f"\n[{context}]\n")
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=log)
    except OSError:
        pass


def _inference_error_message(exc: InferenceError) -> str:
    if isinstance(exc, InferenceTimeoutError):
        return (
            f"{exc.provider.capitalize()} request timed out. "
            "No automatic retry or provider fallback was attempted."
        )
    if isinstance(exc, InferenceConnectionError):
        return (
            f"Leo couldn't connect to {exc.provider.capitalize()}. "
            "Check your internet connection; no automatic retry or provider "
            "fallback was attempted."
        )
    if isinstance(exc, InferenceAuthenticationError):
        if exc.provider == "groq":
            return (
                "Groq rejected its stored credentials or request permissions. "
                "Verify the API key in Windows Credential Manager."
            )
        return f"{exc.provider.capitalize()} rejected authentication or permission."
    if isinstance(exc, InferenceRateLimitError):
        return (
            f"{exc.provider.capitalize()} rate limit or quota was reached. "
            "No automatic retry was attempted."
        )
    if isinstance(exc, InferenceInvalidRequestError):
        if exc.provider == "groq":
            return (
                "Groq rejected the selected model or request. Check "
                "LEO_GROQ_MODEL and the model's current API support."
            )
        return f"{exc.provider.capitalize()} rejected the request or model."
    if isinstance(exc, InferenceServiceError):
        return (
            f"{exc.provider.capitalize()} is temporarily unable to process "
            "the request. No automatic retry or provider fallback was attempted."
        )
    return "Leo couldn't complete the request."


def build_leo():
    """Build and compile the LangGraph brain, or raise an actionable setup error."""
    if not _valid_tool_loop_limit(getattr(settings, "tool_loop_limit", None)):
        raise ValueError(_tool_loop_limit_error())

    required_packages = (
        ("langchain_core", "langchain-core"),
        ("langchain_ollama", "langchain-ollama"),
        ("langgraph", "langgraph"),
    )
    try:
        import importlib
        from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
        from langchain_core.runnables.config import RunnableConfig
        from langgraph.graph import START, MessagesState, StateGraph
        from langgraph.prebuilt import ToolNode, tools_condition
        from core.tools import ALL_TOOLS
    except ImportError as exc:
        record_diagnostic("dependency import", exc)
        missing = next(
            (package for module, package in required_packages
             if not _module_available(importlib, module)),
            None,
        )
        if missing:
            raise RuntimeError(
                f"Missing Python package '{missing}'. Run "
                f"'.\\venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
            ) from exc
        raise RuntimeError(
            "Leo's LangGraph/Ollama integration could not be imported. "
            "See leo.log for the local traceback."
        ) from exc

    try:
        provider = create_inference_provider()
    except Exception as exc:
        provider_name = getattr(settings, "inference_provider", "ollama")
        record_diagnostic(f"{provider_name} initialization", exc)
        if provider_name != "ollama":
            raise RuntimeError(str(exc)) from None
        if not _module_available(importlib, "langchain_ollama"):
            raise RuntimeError(
                "Missing Python package 'langchain-ollama'. Run "
                "'.\\venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
            ) from exc
        raise RuntimeError(
            f"LangGraph/Ollama initialization failed for model '{settings.model}': "
            f"{exc}. Verify Ollama is running at {settings.ollama_url} and that "
            f"'{settings.model}' is installed."
        ) from exc

    class LeoState(MessagesState, total=False):
        selected_tool_names: list[str]
        tool_iterations: int

    def brain_node(state: LeoState) -> dict[str, Any]:
        iterations = state.get("tool_iterations", 0)
        if not _valid_tool_loop_limit(getattr(settings, "tool_loop_limit", None)):
            return {
                "messages": [AIMessage(content=_tool_loop_limit_error())],
                "selected_tool_names": [],
                "tool_iterations": iterations,
            }
        tool_loop_limit = settings.tool_loop_limit
        if not _valid_tool_iteration_count(iterations, tool_loop_limit):
            return {
                "messages": [AIMessage(content=_tool_loop_state_error())],
                "selected_tool_names": [],
                "tool_iterations": 0,
            }

        facts = get_all_facts()
        fact_text = f" Known facts: {'; '.join(facts[:10])}" if facts else ""
        state_messages = state["messages"]
        messages = [SystemMessage(content=SYSTEM_PROMPT + fact_text)] + (
            state_messages[-settings.history_limit:]
        )
        selected_tools = _select_tools(_last_user_text(state_messages), ALL_TOOLS)
        try:
            request = InferenceRequest(
                messages=_inference_messages(messages),
                tools=_tool_definitions(selected_tools),
                temperature=0.0,
                max_output_tokens=150,
            )
            provider_response = provider.invoke(request)
            if provider_response.invalid_tool_calls:
                response = AIMessage(
                    content="Leo couldn't safely use that tool request. Please rephrase."
                )
            else:
                response = _ai_message(provider_response)
        except InferenceError as exc:
            message = _inference_error_message(exc)
            record_diagnostic(
                f"{exc.provider} request",
                InferenceError(exc.provider, message),
            )
            return {
                "messages": [
                    AIMessage(content=f"{message} See leo.log for local diagnostics.")
                ],
                "selected_tool_names": [tool.name for tool in selected_tools],
                "tool_iterations": iterations,
            }
        except Exception as exc:
            record_diagnostic("Ollama request", exc)
            detail = str(exc)
            if "connection" in detail.lower() or "connect" in detail.lower():
                message = (
                    f"Cannot connect to Ollama at {settings.ollama_url}. "
                    "Start the Ollama service and try again."
                )
            elif "not found" in detail.lower() or "pull" in detail.lower():
                message = (
                    f"Ollama model '{settings.model}' is unavailable. "
                    f"Run `ollama pull {settings.model}` and try again."
                )
            else:
                message = "Leo couldn't complete the request."
            return {
                "messages": [AIMessage(content=f"{message} See leo.log for details.")],
                "selected_tool_names": [tool.name for tool in selected_tools],
                "tool_iterations": iterations,
            }

        if _invalid_tool_call_reason(response, selected_tools):
            response = AIMessage(
                content="Leo couldn't safely use that tool request. Please rephrase."
            )
        elif not getattr(response, "tool_calls", []):
            sanitized_content = _sanitize_tool_json_response(
                getattr(response, "content", "")
            )
            if sanitized_content != getattr(response, "content", ""):
                response = AIMessage(content=sanitized_content)
        else:
            requested_calls = len(getattr(response, "tool_calls", []) or [])
            if iterations + requested_calls > tool_loop_limit:
                response = AIMessage(
                    content=(
                        "Leo stopped because the request exceeded the configured "
                        "tool-call limit."
                    )
                )
            else:
                iterations += requested_calls
        return {
            "messages": [response],
            "selected_tool_names": [tool.name for tool in selected_tools],
            "tool_iterations": iterations,
        }

    def tools_node(
        state: LeoState, config: RunnableConfig
    ) -> dict[str, list[Any]]:
        last_message = state["messages"][-1]
        calls = getattr(last_message, "tool_calls", []) or []
        if not _valid_tool_loop_limit(getattr(settings, "tool_loop_limit", None)):
            return {
                "messages": [
                    ToolMessage(
                        content=_tool_loop_limit_error(),
                        tool_call_id=call["id"],
                        name=call["name"],
                    )
                    for call in calls
                ]
            }
        iterations = state.get("tool_iterations", 0)
        if not _valid_tool_iteration_count(
            iterations, settings.tool_loop_limit
        ):
            return {
                "messages": [
                    ToolMessage(
                        content=_tool_loop_state_error(),
                        tool_call_id=call["id"],
                        name=call["name"],
                    )
                    for call in calls
                ]
            }

        allowed_names = set(state.get("selected_tool_names", []))
        selected_tools = [
            tool for tool in ALL_TOOLS if tool.name in allowed_names
        ]
        if _invalid_tool_call_reason(last_message, selected_tools):
            return {
                "messages": [
                    ToolMessage(
                        content="Tool request rejected by Leo's safety checks.",
                        tool_call_id=call.get("id", ""),
                        name=call.get("name", "unknown"),
                    )
                    for call in calls
                ]
            }
        try:
            return ToolNode(selected_tools).invoke(state, config=config)
        except Exception as exc:
            record_diagnostic("tool execution", exc)
            return {
                "messages": [
                    ToolMessage(
                        content="The requested tool could not be completed safely.",
                        tool_call_id=call["id"],
                        name=call["name"],
                    )
                    for call in calls
                ]
            }

    try:
        graph = StateGraph(LeoState)
        graph.add_node("brain", brain_node)
        graph.add_node("tools", tools_node)
        graph.add_edge(START, "brain")
        graph.add_conditional_edges("brain", tools_condition)
        graph.add_edge("tools", "brain")
        return graph.compile()
    except Exception as exc:
        record_diagnostic("LangGraph initialization", exc)
        raise RuntimeError(
            f"LangGraph initialization failed: {exc}. See leo.log for the "
            "local traceback."
        ) from exc


def _module_available(importlib: Any, module: str) -> bool:
    try:
        importlib.import_module(module)
    except ImportError:
        return False
    return True


def is_greeting(text: str) -> bool:
    cleaned = text.lower().strip().rstrip(".!?,")
    return any(cleaned.startswith(greeting) for greeting in SIMPLE_GREETINGS)


def try_handle_remember(user_input: str) -> str | None:
    lowered = user_input.lower().strip()
    for trigger in REMEMBER_TRIGGERS:
        if lowered.startswith(trigger):
            fact = user_input[len(trigger):].strip()
            if fact:
                save_fact(fact)
                return f"Got it, I'll remember: {fact}"
    return None


def clean_response(content: Any) -> str:
    text = _sanitize_tool_json_response(content)
    if not text.strip() or text.strip().startswith("{"):
        return "Sorry, I didn't catch that clearly. Could you repeat it?"
    return text.strip()


def run_text_mode() -> None:
    init_db()
    leo = build_leo()
    conversation = load_recent_history()
    print(f"Leo is online using Ollama model {settings.model}. Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if is_greeting(user_input):
            reply = "Hey! How can I help you today?"
        else:
            reply = try_handle_remember(user_input)
            if not reply:
                save_message("user", user_input)
                conversation.append({"role": "user", "content": user_input})
                result = leo.invoke({"messages": conversation[-settings.history_limit:]})
                conversation = result["messages"][-settings.history_limit:]
                reply = clean_response(conversation[-1].content)
        save_message("assistant", reply)
        print(f"Leo: {reply}\n")


if __name__ == "__main__":
    run_text_mode()
