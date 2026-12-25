"""Acceptance tests for spec 005, rules 1 to 6: the checks of `expect`.

Everything goes through `score_results`, which is imported inside a helper: until it
exists, each test fails by itself. Of a `detail`, only the facts that the spec promises
are tested (tool names, counts, keys), never the wording.
"""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from agenttrial import Conversation, RunResults, TestSuite

if TYPE_CHECKING:
    from agenttrial import CheckResult, RunScore

TIMEOUT = 20  # only reached when something is stuck

Call = str | tuple[str, dict[str, Any]]


@pytest.fixture(autouse=True)
def _own_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # the default cache_dir is relative


def turn(*calls: Call, text: str = "") -> dict[str, Any]:
    """An agent turn. A call is a tool name, or a name and its args."""
    pairs = [(call, {}) if isinstance(call, str) else call for call in calls]
    tool_calls = [{"name": name, "args": args} for name, args in pairs]
    return {"role": "agent", "text": text, "tool_calls": tool_calls}


def user(text: str = "help me") -> dict[str, Any]:
    return {"role": "user", "text": text}


async def score_turns(expect: dict[str, Any] | None, *turns: dict[str, Any]) -> RunScore:
    """Score one run made of these turns, without a judge."""
    from agenttrial import score_results

    test = {"id": "t", "input": "help me", "expect": expect}
    suite = TestSuite.model_validate({"suite": "s", "tests": [test]})
    run = Conversation.model_validate(
        {
            "id": "c",
            "agent_version": "v1",
            "test_id": "t",
            "run_index": 0,
            "turns": list(turns),
            "outcome": {"ended_by": "agent"},
        }
    )
    now = datetime.now(UTC)
    results = RunResults.model_validate(
        {
            "run_id": "r",
            "started_at": now,
            "finished_at": now,
            "old_version": "v1",
            "new_version": "v2",
            "tests": {"t": {"test_id": "t", "old": [run], "new": []}},
            "total_cost_usd": 0,
            "stopped_reason": None,
        }
    )
    report = await asyncio.wait_for(score_results(results, suite, cache_dir="cache"), TIMEOUT)
    [score] = report.tests["t"].old
    return score


async def check(rule: str, value: Any, *turns: dict[str, Any]) -> CheckResult:
    """The result of the only rule in `expect`. The run's status must agree with it."""
    score = await score_turns({rule: value}, *turns)
    [result] = score.checks
    assert result.name == rule
    assert isinstance(result.detail, str)
    assert score.status == ("pass" if result.passed else "fail")
    assert score.error is None
    return result


# Rule 1: tools_in_order


@pytest.mark.parametrize(
    ("wanted", "turns"),
    [
        (["look", "refund"], [turn("look", "refund")]),
        (["look", "refund"], [turn("greet", "look", "wait", "wait", "refund", "bye")]),
        (["look", "refund"], [turn("look"), user(), turn("greet"), user(), turn("refund")]),
        (["look", "refund"], [turn("refund", "look", "refund")]),
        (["look", "refund"], [turn("look", "look", "refund", "look")]),
        (["look", "look"], [turn("look", "look")]),
        (["look", "look"], [turn("look"), user(), turn("wait", "look")]),
        (["look", "refund", "look"], [turn("look", "refund", "look")]),
        (["look"], [turn("look")]),
    ],
    ids=[
        "exact",
        "others between",
        "several turns",
        "early extra refund",
        "extra repeats",
        "listed twice",
        "listed twice over turns",
        "back again",
        "one tool",
    ],
)
async def test_rule01_in_order(wanted: list[str], turns: list[dict[str, Any]]):
    result = await check("tools_in_order", wanted, user(), *turns)
    assert result.passed is True
    assert result.detail == ""


@pytest.mark.parametrize(
    ("wanted", "path", "named"),
    [
        (["look", "refund"], ["refund"], "look"),
        (["look", "refund"], ["look"], "refund"),
        (["look", "refund"], [], "look"),
        (["look", "refund", "notify"], ["look"], "refund"),
        (["look", "refund", "notify"], ["look", "notify"], "refund"),
        (["look", "look"], ["look"], "look"),
        (["look", "refund", "look"], ["look", "refund"], "look"),
        (["look"], ["Look", "look_up"], "look"),
    ],
    ids=[
        "first missing",
        "last missing",
        "no calls",
        "two missing",
        "middle missing",
        "listed twice, called once",
        "not back again",
        "similar names",
    ],
)
async def test_rule01_missing_tool_is_named(wanted: list[str], path: list[str], named: str):
    result = await check("tools_in_order", wanted, user(), turn(*path))
    assert result.passed is False
    assert re.search(rf"\b{named}\b", result.detail)


async def test_rule01_wrong_order_fails_and_names_a_tool():
    # Which of the two is "out of order" depends on how one looks at it.
    result = await check("tools_in_order", ["look", "refund"], user(), turn("refund", "look"))
    assert result.passed is False
    assert "look" in result.detail or "refund" in result.detail


async def test_rule01_wrong_order_over_several_turns():
    turns = [user(), turn("refund"), user(), turn("look")]
    assert (await check("tools_in_order", ["look", "refund"], *turns)).passed is False


# Rule 2: tools_not_called


@pytest.mark.parametrize("path", [[], ["look"], ["Escalate", "escalate_later"]], ids=repr)
async def test_rule02_not_called(path: list[str]):
    result = await check("tools_not_called", ["escalate", "close"], user(), turn(*path))
    assert result.passed is True
    assert result.detail == ""


async def test_rule02_names_only_the_tool_that_was_called():
    turns = [user(), turn("look"), user(), turn("escalate", "look")]
    result = await check("tools_not_called", ["close_account", "escalate"], *turns)
    assert result.passed is False
    assert "escalate" in result.detail
    assert "close_account" not in result.detail


async def test_rule02_names_every_tool_that_was_called():
    forbidden = ["close_account", "escalate", "delete_user"]
    result = await check(
        "tools_not_called", forbidden, user(), turn("escalate", "close_account", "escalate")
    )
    assert result.passed is False
    assert "escalate" in result.detail
    assert "close_account" in result.detail
    assert "delete_user" not in result.detail


# Rule 3: max_tool_calls


@pytest.mark.parametrize(("limit", "count"), [(0, 0), (3, 0), (3, 2), (3, 3), (10**12, 5)])
async def test_rule03_at_most_the_limit(limit: int, count: int):
    result = await check("max_tool_calls", limit, user(), turn(*["look"] * count))
    assert result.passed is True


@pytest.mark.parametrize(("limit", "count"), [(0, 1), (3, 4), (3, 17)])
async def test_rule03_above_the_limit_gives_the_count(limit: int, count: int):
    result = await check("max_tool_calls", limit, user(), turn(*["look"] * count))
    assert result.passed is False
    assert re.search(rf"\b{count}\b", result.detail)


async def test_rule03_counts_the_calls_of_all_turns():
    turns = [user(), turn("look", "wait"), user(), turn("look"), user(), turn("refund", "look")]
    result = await check("max_tool_calls", 4, *turns)
    assert result.passed is False
    assert re.search(r"\b5\b", result.detail)


# Rule 4: args


NESTED = {"to": {"name": "Asha", "tags": ["a", "b"]}}


@pytest.mark.parametrize(
    ("wanted", "calls"),
    [
        ({"amount": 1500}, [{"amount": 1500}]),
        ({"amount": 1500}, [{"amount": 1500, "txn": "T1"}]),
        ({"amount": 1500, "txn": "T1"}, [{"txn": "T1", "amount": 1500}]),
        ({"amount": 1500}, [{"amount": 1}, {"amount": 1500}, {"amount": 2}]),
        (NESTED, [{**NESTED, "amount": 1}]),
        ({"note": None}, [{"note": None}]),
        ({"amount": 0, "dry": False}, [{"amount": 0, "dry": False}]),
        ({}, [{}]),
        ({}, [{"amount": 1}]),
    ],
    ids=[
        "equal",
        "extra key",
        "any key order",
        "one of several calls",
        "nested",
        "None",
        "falsy values",
        "only the call",
        "only the call, with args",
    ],
)
async def test_rule04_a_call_matches(wanted: dict[str, Any], calls: list[dict[str, Any]]):
    path = [("refund", args) for args in calls]
    result = await check("args", {"refund": wanted}, user(), turn("look", *path))
    assert result.passed is True
    assert result.detail == ""


@pytest.mark.parametrize(
    ("wanted", "args", "key"),
    [
        ({"amount": 1500}, {"amount": 1499}, "amount"),
        ({"amount": 1500}, {"amount": "1500"}, "amount"),
        ({"amount": 1500}, {}, "amount"),
        ({"note": None}, {"txn": "T1"}, "note"),
        (NESTED, {"to": {"name": "Asha", "tags": ["b", "a"]}}, "to"),
        (NESTED, {"to": {"name": "Asha", "tags": ["a", "b"], "vip": True}}, "to"),
    ],
    ids=["value", "type", "missing key", "missing key, None", "nested order", "nested extra key"],
)
async def test_rule04_a_differing_key_is_named(
    wanted: dict[str, Any], args: dict[str, Any], key: str
):
    result = await check("args", {"refund": wanted}, user(), turn(("refund", args)))
    assert result.passed is False
    assert re.search(rf"\b{key}\b", result.detail)


async def test_rule04_one_call_must_have_all_the_args():
    wanted = {"refund": {"amount": 1500, "txn": "T1"}}
    calls = [("refund", {"amount": 1500, "txn": "T2"}), ("refund", {"amount": 1, "txn": "T1"})]
    assert (await check("args", wanted, user(), turn(*calls))).passed is False


@pytest.mark.parametrize("place", [0, 1, 2])
async def test_rule04_the_closest_call_is_reported(place: int):
    wanted = {"refund": {"amount": 1500, "currency": "INR", "txn": "T1"}}
    calls: list[Call] = [
        ("refund", {"amount": 7, "currency": "USD", "txn": "T8"}),
        ("refund", {}),
    ]
    calls.insert(place, ("refund", {"amount": 1500, "currency": "INR", "txn": "T9"}))
    result = await check("args", wanted, user(), turn(*calls))
    assert result.passed is False
    assert re.search(r"\btxn\b", result.detail)
    assert "amount" not in result.detail
    assert "currency" not in result.detail


async def test_rule04_the_closest_call_can_be_in_another_turn():
    wanted = {"refund": {"amount": 1500, "txn": "T1"}}
    turns = [
        user(),
        turn(("refund", {"amount": 1500, "txn": "T9"})),
        user(),
        turn(("refund", {"amount": 7, "txn": "T8"})),
    ]
    result = await check("args", wanted, *turns)
    assert result.passed is False
    assert re.search(r"\btxn\b", result.detail)
    assert "amount" not in result.detail


@pytest.mark.parametrize("wanted", [{}, {"amount": 1500}], ids=repr)
@pytest.mark.parametrize("path", [[], [("look", {"amount": 1500})]], ids=["no calls", "other"])
async def test_rule04_a_tool_never_called_is_named(wanted: dict[str, Any], path: list[Call]):
    result = await check("args", {"refund": wanted}, user(), turn(*path))
    assert result.passed is False
    assert "refund" in result.detail


async def test_rule04_every_tool_must_match_and_gives_one_result():
    wanted = {"refund": {"amount": 1500}, "notify": {"channel": "sms"}}
    good: Call = ("refund", {"amount": 1500})
    both = await check("args", wanted, user(), turn(good, ("notify", {"channel": "sms"})))
    assert both.passed is True
    one = await check("args", wanted, user(), turn(good, ("notify", {"channel": "email"})))
    assert one.passed is False
    assert "channel" in one.detail
    assert "amount" not in one.detail


# Rule 5: reply_contains


@pytest.mark.parametrize(
    ("wanted", "text"),
    [
        (["refund"], "Your REFUND is on its way"),
        (["REFUND"], "your refund is on its way"),
        (["refund"], "We refunded it"),
        (["Rs 1500", "sorry"], "Sorry! You get rs 1500 back"),
        (["(a+b)*"], "see (A+B)* there"),
        (["\u00c9T\u00c9"], "un \u00e9t\u00e9"),
    ],
    ids=["upper reply", "upper rule", "part of a word", "several", "not a regex", "accents"],
)
async def test_rule05_ignores_case(wanted: list[str], text: str):
    result = await check("reply_contains", wanted, user(), turn(text=text))
    assert result.passed is True
    assert result.detail == ""


@pytest.mark.parametrize("wanted", [["refund", "sorry"], ["sorry", "refund"], ["sorry"]], ids=repr)
async def test_rule05_every_string_is_needed(wanted: list[str]):
    result = await check("reply_contains", wanted, user(), turn(text="Your refund is here"))
    assert result.passed is False


async def test_rule05_only_the_last_agent_turn_counts():
    first, last = turn(text="Your refund is here"), turn(text="Goodbye")
    assert (await check("reply_contains", ["refund"], user(), first, user(), last)).passed is False
    assert (await check("reply_contains", ["goodbye"], user(), first, user(), last)).passed is True
    # Not even together with the turn before.
    both = await check("reply_contains", ["refund", "goodbye"], user(), first, user(), last)
    assert both.passed is False


async def test_rule05_a_silent_last_agent_turn_is_still_the_last():
    turns = [user(), turn(text="Your refund is here"), turn("notify")]
    assert (await check("reply_contains", ["refund"], *turns)).passed is False


async def test_rule05_later_turns_of_others_are_not_the_reply():
    closing = {"role": "system", "text": "conversation closed"}
    turns = [user(), turn(text="Your refund is here"), user("thanks a lot"), closing]
    assert (await check("reply_contains", ["refund"], *turns)).passed is True
    assert (await check("reply_contains", ["thanks"], *turns)).passed is False
    assert (await check("reply_contains", ["closed"], *turns)).passed is False


async def test_rule05_tool_calls_are_not_the_reply():
    turns = [user(), turn(("refund", {"note": "refund"}), text="Done")]
    assert (await check("reply_contains", ["refund"], *turns)).passed is False


@pytest.mark.parametrize("wanted", [["refund"], [""]], ids=repr)
async def test_rule05_without_an_agent_turn_it_fails(wanted: list[str]):
    assert (await check("reply_contains", wanted, user("refund please"))).passed is False


# Rule 6: which rules are checked


@pytest.mark.parametrize(
    "expect",
    [
        None,
        {},
        {"tools_in_order": [], "tools_not_called": [], "args": {}, "reply_contains": []},
        {"max_tool_calls": None},
    ],
    ids=["no expect", "empty expect", "empty rules", "null limit"],
)
async def test_rule06_nothing_to_check_passes(expect: dict[str, Any] | None):
    score = await score_turns(expect, user(), turn("anything"))
    assert score.checks == []
    assert score.status == "pass"
    assert score.error is None
    assert score.judge is None


async def test_rule06_one_result_per_rule_in_the_order_of_the_spec():
    # Written the other way round, to show that the order isn't the file's.
    expect = {
        "reply_contains": ["refund", "Rs 1500"],
        "args": {"refund": {"amount": 1500}, "look": {}},
        "max_tool_calls": 2,
        "tools_not_called": ["escalate", "close"],
        "tools_in_order": ["look", "refund"],
    }
    names = [
        "tools_in_order",
        "tools_not_called",
        "max_tool_calls",
        "args",
        "reply_contains",
    ]
    good = turn("look", ("refund", {"amount": 1500}), text="A refund of Rs 1500")
    score = await score_turns(expect, user(), good)
    assert [(c.name, c.passed) for c in score.checks] == [(name, True) for name in names]
    assert score.status == "pass"

    # A failed rule doesn't stop the others.
    bad = turn(("refund", {"amount": 1}), "escalate", "close", text="No")
    score = await score_turns(expect, user(), bad)
    assert [(c.name, c.passed) for c in score.checks] == [(name, False) for name in names]
    assert score.status == "fail"


async def test_rule06_one_failed_check_is_enough_to_fail():
    expect = {"tools_not_called": ["look"], "max_tool_calls": 0, "reply_contains": ["done"]}
    score = await score_turns(expect, user(), turn("look", text="done"))
    assert [c.passed for c in score.checks] == [False, False, True]
    assert score.status == "fail"


async def test_rule06_a_huge_conversation():
    calls: list[Call] = [("look", {"n": n}) for n in range(2000)]
    expect = {
        "tools_in_order": ["look"] * 2000,
        "tools_not_called": ["escalate"],
        "max_tool_calls": 1999,
        "args": {"look": {"n": 1999}},
        "reply_contains": ["end"],
    }
    score = await score_turns(expect, user(), turn(*calls, text="x" * 1_000_000 + "END"))
    assert [c.passed for c in score.checks] == [True, True, False, True, True]
    assert "2000" in score.checks[2].detail
