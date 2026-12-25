from typing import Any

import pytest

from agenttrial.evals.rules import run_checks
from agenttrial.format import Conversation
from agenttrial.suite import Expect


def conversation(*calls: tuple[str, dict[str, Any]], reply: str = "") -> Conversation:
    tool_calls = [{"name": name, "args": args} for name, args in calls]
    turn = {"role": "agent", "text": reply, "tool_calls": tool_calls}
    return Conversation.model_validate(
        {"id": "c", "agent_version": "v1", "turns": [turn], "outcome": {"ended_by": "agent"}}
    )


def detail(expect: dict[str, Any], run: Conversation) -> str:
    [result] = run_checks(Expect.model_validate(expect), run)
    assert result.passed is (result.detail == "")
    return result.detail


@pytest.mark.parametrize(
    ("wanted", "path", "expected"),
    [
        (["look", "refund"], ["look", "refund"], ""),
        (["look", "refund"], ["refund"], "missing look before refund"),
        (["look", "refund"], ["look"], "missing refund"),
        (["look", "refund"], ["refund", "look"], "refund called too early, before look"),
        (["look", "look"], ["look"], "not enough calls to look: needed 2, made 1"),
    ],
)
def test_tools_in_order_detail(wanted: list[str], path: list[str], expected: str):
    run = conversation(*[(name, {}) for name in path])
    assert detail({"tools_in_order": wanted}, run) == expected


def test_args_reports_the_first_of_the_closest_calls():
    run = conversation(("pay", {"a": 1, "b": 0}), ("pay", {"a": 0, "b": 2}))
    assert detail({"args": {"pay": {"a": 1, "b": 2}}}, run) == "pay: b expected 2, got 0"


@pytest.mark.parametrize(
    "actual", ["x" * 10_000, [["y" * 100] * 100] * 100, 10**5000], ids=["str", "nested", "int"]
)
def test_args_shortens_long_values(actual: Any):
    text = detail({"args": {"pay": {"note": "n"}}}, conversation(("pay", {"note": actual})))
    assert text.startswith("pay: note expected 'n', got ")
    assert len(text) < 200


def test_no_rules_no_results():
    empty = {"tools_in_order": [], "tools_not_called": [], "args": {}, "reply_contains": []}
    assert run_checks(None, conversation()) == []
    assert run_checks(Expect.model_validate(empty), conversation()) == []


def test_zero_tool_calls_is_a_rule():
    assert detail({"max_tool_calls": 0}, conversation(("look", {}))) != ""


def test_reply_is_compared_with_casefold():
    assert detail({"reply_contains": ["STRASSE"]}, conversation(reply="Hauptstra\u00dfe")) == ""
