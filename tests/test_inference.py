from dataclasses import FrozenInstanceError

import pytest

from core.inference import (
    ChatMessage,
    InferenceRequest,
    InferenceResponse,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


def test_inference_contracts_have_provider_neutral_defaults():
    request = InferenceRequest(messages=[ChatMessage(role="user", content="Hello")])

    assert request.tools == ()
    assert request.temperature == 0.0
    assert request.max_output_tokens == 150
    assert request.timeout_seconds == 60.0
    assert InferenceResponse(content="Hi").tool_calls == ()
    assert TokenUsage(input_tokens=3, output_tokens=2, total_tokens=5).total_tokens == 5
    assert ToolDefinition(
        name="lookup",
        description="Read a value.",
        json_schema={"type": "object"},
    ).name == "lookup"
    assert ToolCall(id="call-1", name="lookup", arguments={}).id == "call-1"


def test_inference_contract_dataclasses_are_immutable():
    message = ChatMessage(role="user", content="Hello")

    with pytest.raises(FrozenInstanceError):
        message.content = "Changed"
