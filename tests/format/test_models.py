from pathlib import Path

import pytest
from pydantic import ValidationError

from agenttrial import SCHEMA_VERSION, Conversation, Outcome, ToolCall, Turn

SAMPLES = Path(__file__).parents[2] / "examples" / "payease" / "conversations"


def make_conversation(**overrides) -> Conversation:
    data = {
        "id": "c1",
        "agent_version": "v1",
        "turns": [
            Turn(role="user", text="refund please"),
            Turn(
                role="agent",
                text="done",
                tool_calls=[
                    ToolCall(name="check_txn_status", args={"txn_id": "T1"}),
                    ToolCall(name="refund", args={"txn_id": "T1", "amount": 10}),
                ],
            ),
        ],
        "outcome": Outcome(ended_by="agent"),
    }
    data.update(overrides)
    return Conversation(**data)


def test_defaults():
    conv = make_conversation()
    assert conv.schema_version == SCHEMA_VERSION == 1
    assert conv.mode == "text"
    assert not conv.errored


def test_tool_path_keeps_call_order():
    assert make_conversation().tool_path == ["check_txn_status", "refund"]


def test_json_round_trip():
    conv = make_conversation(cost_usd=0.002)
    assert Conversation.from_json(conv.to_json()) == conv


def test_total_tokens_none_when_unreported():
    assert make_conversation().total_tokens is None


def test_only_agent_turns_call_tools():
    with pytest.raises(ValidationError, match="only agent turns"):
        Turn(role="user", tool_calls=[ToolCall(name="refund")])


def test_error_outcome_needs_message():
    with pytest.raises(ValidationError, match="error message"):
        Outcome(ended_by="error")


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        ToolCall.model_validate({"name": "refund", "argz": {}})


@pytest.mark.parametrize(
    "field,value",
    [("cost_usd", -1.0), ("run_index", -1), ("turns", []), ("agent_version", "")],
)
def test_bad_values_rejected(field, value):
    with pytest.raises(ValidationError):
        make_conversation(**{field: value})


def test_negative_latency_rejected():
    with pytest.raises(ValidationError):
        ToolCall(name="refund", latency_ms=-5)


def test_sample_good_refund():
    conv = Conversation.from_json((SAMPLES / "good_refund.json").read_text())
    assert conv.tool_path == ["check_txn_status", "refund"]
    assert conv.total_tokens == 876


def test_sample_skipped_check():
    conv = Conversation.from_json((SAMPLES / "skipped_check.json").read_text())
    assert "check_txn_status" not in conv.tool_path


def test_sample_crash_counts_as_error():
    conv = Conversation.from_json((SAMPLES / "crash.json").read_text())
    assert conv.errored
    assert conv.turns[1].tool_calls[0].error is not None
