"""Acceptance tests for spec 007, rules 1 to 3, 6 and 7: `diff_paths` finds the most common
path of each version, the steps between the two, and how often each tool was used.

`diff_paths` is imported inside a helper: until it exists, each test fails by itself. The
notable lines and the summary made from them are tested in test_diff_notable.py.
"""

from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import agenttrial
from agenttrial import Conversation, RunResults, TestSuite, run_suite

if TYPE_CHECKING:
    from agenttrial import PathDiff

TIMEOUT = 60  # only reached when something is stuck
CONVERSATIONS = Path(__file__).parents[2] / "examples" / "payease" / "conversations"

ToolPath = list[str]
CHECK, REFUND = "check_txn_status", "refund"


def make_run(path: ToolPath, version: str, index: int, *, crashed: bool = False) -> Conversation:
    """A run that called these tools, one agent turn for each."""
    calls = [{"role": "agent", "tool_calls": [{"name": name}]} for name in path]
    return Conversation.model_validate(
        {
            "id": f"{version}-{index}",
            "agent_version": version,
            "test_id": "t",
            "run_index": index,
            "turns": [{"role": "user", "text": "help me"}, *calls],
            "outcome": {
                "ended_by": "error" if crashed else "agent",
                "error": "BotError: boom" if crashed else None,
            },
        }
    )


def make_side(version: str, valid: list[ToolPath], crashed: list[ToolPath]) -> list[Conversation]:
    runs = [make_run(path, version, i, crashed=True) for i, path in enumerate(crashed)]
    return runs + [make_run(path, version, i) for i, path in enumerate(valid, len(crashed))]


def make_results(tests: dict[str, tuple[list[Conversation], list[Conversation]]]) -> RunResults:
    now = datetime.now(UTC)
    return RunResults.model_validate(
        {
            "run_id": "r",
            "started_at": now,
            "finished_at": now,
            "old_version": "v1",
            "new_version": "v2",
            "tests": {
                test_id: {"test_id": test_id, "old": old, "new": new}
                for test_id, (old, new) in tests.items()
            },
            "total_cost_usd": 0,
            "stopped_reason": None,
        }
    )


def diff_paths(results: RunResults, **options: Any) -> dict[str, PathDiff]:
    from agenttrial import diff_paths

    return diff_paths(results, **options)


def diff_one(
    old: list[ToolPath],
    new: list[ToolPath],
    *,
    old_crashed: list[ToolPath] | None = None,
    new_crashed: list[ToolPath] | None = None,
) -> PathDiff:
    sides = make_side("v1", old, old_crashed or []), make_side("v2", new, new_crashed or [])
    return diff_paths(make_results({"t": sides}))["t"]


def stat(path: ToolPath, share: float, count: int) -> dict[str, Any]:
    return {"path": path, "share": pytest.approx(share), "count": count}


def op(name: str, tools: ToolPath, new_tools: ToolPath | None = None) -> dict[str, Any]:
    return {"op": name, "tools": tools, "new_tools": new_tools}


def ops_of(diff: PathDiff) -> list[dict[str, Any]]:
    return [step.model_dump() for step in diff.ops]


def rates_of(diff: PathDiff) -> list[tuple[str, Any, Any, Any]]:
    return [(r.tool, r.old_rate, r.new_rate, r.change) for r in diff.tool_rates]


def rate(tool: str, old: float, new: float) -> tuple[str, Any, Any, Any]:
    return tool, pytest.approx(old), pytest.approx(new), pytest.approx(new - old)


# The names, the models and the examples


def test_public_names():
    import agenttrial.diff

    assert {"diff_paths", "PathDiff"} <= set(agenttrial.__all__)
    assert agenttrial.PathDiff.__name__ == "PathDiff"
    for name in ("PathStat", "PathOp", "ToolRate"):
        assert hasattr(agenttrial.diff, name)
        assert not hasattr(agenttrial, name)


def test_signature_of_diff_paths():
    from agenttrial import diff_paths

    results, min_rate_change = inspect.signature(diff_paths).parameters.values()
    assert results.name == "results"
    assert min_rate_change.name == "min_rate_change"
    assert min_rate_change.kind is inspect.Parameter.KEYWORD_ONLY
    assert min_rate_change.default == 0.3


def test_example_of_the_spec():
    old = [[CHECK, REFUND]] * 19 + [[REFUND]]
    new = [[REFUND]] * 18 + [[CHECK, REFUND]] * 2
    assert diff_one(old, new).model_dump() == {
        "test_id": "t",
        "top_old": stat([CHECK, REFUND], 0.95, 19),
        "top_new": stat([REFUND], 0.90, 18),
        "ops": [op("delete", [CHECK]), op("equal", [REFUND])],
        "tool_rates": [
            {
                "tool": CHECK,
                "old_rate": pytest.approx(0.95),
                "new_rate": pytest.approx(0.10),
                "change": pytest.approx(-0.85),
            },
            {"tool": REFUND, "old_rate": 1, "new_rate": 1, "change": 0},
        ],
        "notable": ["skipped check_txn_status (95% -> 10% of runs)"],
        "summary": "skipped check_txn_status",
        "old_valid": 20,
        "new_valid": 20,
        "old_errors": 0,
        "new_errors": 0,
    }


def test_payease_sample_conversations():
    old, new = (
        Conversation.from_json((CONVERSATIONS / name).read_bytes())
        for name in ("good_refund.json", "skipped_check.json")
    )
    d = diff_paths(make_results({"refund_failed_payment": ([old], [new])}))["refund_failed_payment"]
    assert d.summary == "skipped check_txn_status"
    assert d.notable == [
        "skipped check_txn_status (100% -> 0% of runs)",
        "average tool calls 2.0 -> 1.0",
    ]
    assert ops_of(d) == [op("delete", [CHECK]), op("equal", [REFUND])]


@pytest.mark.parametrize("new", [[["b", "c"]], []], ids=["all fields set", "top_new is None"])
def test_json_round_trip(new: list[ToolPath]):
    from agenttrial import PathDiff

    d = diff_one([["a", "c"]], new)
    assert PathDiff.model_validate_json(d.model_dump_json()) == d


def test_models_reject_unknown_fields():
    d = diff_one([["a"]], [["b"]])
    for model in (d, d.top_old, d.ops[0], d.tool_rates[0]):
        assert model is not None
        with pytest.raises(ValueError, match="surprise"):
            type(model).model_validate({**model.model_dump(), "surprise": 1})


def test_one_entry_per_test_in_the_same_order():
    sides = make_side("v1", [["a"]], []), make_side("v2", [["b"]], [])
    diffs = diff_paths(make_results({"z": sides, "a": ([], []), "m": sides}))
    assert [(test_id, d.test_id) for test_id, d in diffs.items()] == [
        ("z", "z"),
        ("a", "a"),
        ("m", "m"),
    ]


def test_no_tests_gives_an_empty_dict():
    assert diff_paths(make_results({})) == {}


# Rule 1: the most common path


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([["a"], ["b", "b", "c"], ["b", "b", "c"]], stat(["b", "b", "c"], 2 / 3, 2)),
        ([["a", "b"], ["z"]], stat(["z"], 1 / 2, 1)),
        ([["a"], []], stat([], 1 / 2, 1)),
        ([["b", "a"], ["a", "c"], ["a", "b"]], stat(["a", "b"], 1 / 3, 1)),
        # Joined with a comma, the second path would come first.
        ([["a!", "b"], ["a", "z"]], stat(["a", "z"], 1 / 2, 1)),
        # Joined with a space, the first two paths would be the same one.
        ([["a b"]] * 2 + [["a", "b"]] * 2 + [["c"]] * 3, stat(["c"], 3 / 7, 3)),
        ([[], [], ["a"]], stat([], 2 / 3, 2)),
    ],
    ids=[
        "most runs",
        "tie: shorter",
        "tie: empty is shortest",
        "tie: alphabetical",
        "tie: name by name",
        "names with spaces",
        "no tool calls",
    ],
)
def test_rule1_most_common_path(runs: list[ToolPath], expected: dict[str, Any]):
    d = diff_one(runs, runs)
    assert d.top_old is not None and d.top_new is not None
    assert d.top_old.model_dump() == expected
    assert d.top_new.model_dump() == expected


# Rule 2: the steps from the old path to the new one


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("ab", "ab", [("equal", "ab")]),
        ("ac", "abbc", [("equal", "a"), ("insert", "bb"), ("equal", "c")]),
        ("abc", "axyc", [("equal", "a"), ("replace", "b", "xy"), ("equal", "c")]),
        ("ab", "ba", [("insert", "b"), ("equal", "a"), ("delete", "b")]),
        ("", "a", [("insert", "a")]),
        ("a", "", [("delete", "a")]),
        ("", "", []),
    ],
    ids=["same", "insert", "replace", "swap", "from empty", "to empty", "both empty"],
)
def test_rule2_ops(old: str, new: str, expected: list[tuple[str, ...]]):
    # Every letter is a tool.
    steps = [op(name, *(list(tools) for tools in sides)) for name, *sides in expected]
    assert ops_of(diff_one([list(old)], [list(new)])) == steps


def test_rule2_long_paths_are_matched_exactly():
    # From 200 elements on, SequenceMatcher ignores frequent ones unless autojunk is off.
    same = ["look"] * 250
    assert ops_of(diff_one([["greet", *same]], [same])) == [
        op("delete", ["greet"]),
        op("equal", same),
    ]


# Rule 3: how often each tool was used


def test_rule3_rates_count_runs_and_largest_change_comes_first():
    old = [["same", "less", "less"], ["same", "less"], ["same", "less"], ["same"]]
    new = [["same", "more"], ["same", "less"], ["same"], ["same"]]
    assert rates_of(diff_one(old, new)) == [
        rate("less", 3 / 4, 1 / 4),
        rate("more", 0, 1 / 4),
        rate("same", 1, 1),
    ]


def test_rule3_equal_changes_are_sorted_by_name():
    # 7/10 -> 4/10 and 1/10 -> 4/10 are the same change, but not as floats.
    old = [["a", "d"]] + [["a"]] * 6 + [["c", "b"]] * 3
    new = [["a", "d"]] * 4 + [["c", "b"]] * 3 + [[]] * 3
    assert [r.tool for r in diff_one(old, new).tool_rates] == ["a", "d", "b", "c"]


# Crashed runs, and rule 6: no valid runs


def test_crashed_runs_only_count_as_errors():
    d = diff_one([["a"]] * 2, [["a"]], old_crashed=[["x"] * 9] * 3, new_crashed=[["y"]] * 4)
    assert (d.old_valid, d.new_valid, d.old_errors, d.new_errors) == (2, 1, 3, 4)
    assert d.top_old is not None and d.top_new is not None
    assert d.top_old.model_dump() == stat(["a"], 1, 2)
    assert d.top_new.model_dump() == stat(["a"], 1, 1)
    assert rates_of(d) == [rate("a", 1, 1)]
    assert (d.notable, d.summary) == ([], "same path")


@pytest.mark.parametrize("crashed", [0, 3], ids=["no runs", "all crashed"])
@pytest.mark.parametrize(
    ("old", "new", "summary"),
    [
        ([], [["a"], ["a"]], "no valid runs in old"),
        ([["a"], ["a"]], [], "no valid runs in new"),
        ([], [], "no valid runs in old or new"),
    ],
    ids=["old", "new", "both"],
)
def test_rule6_no_valid_runs(old: list[ToolPath], new: list[ToolPath], summary: str, crashed: int):
    old_errors, new_errors = (0 if side else crashed for side in (old, new))
    d = diff_one(old, new, old_crashed=[["x"]] * old_errors, new_crashed=[["x"]] * new_errors)
    assert d.model_dump() == {
        "test_id": "t",
        "top_old": stat(["a"], 1, 2) if old else None,
        "top_new": stat(["a"], 1, 2) if new else None,
        "ops": [],
        "tool_rates": [],
        "notable": [],
        "summary": summary,
        "old_valid": len(old),
        "new_valid": len(new),
        "old_errors": old_errors,
        "new_errors": new_errors,
    }


# Rule 7: pure and deterministic


def test_rule7_same_result_every_time_and_input_is_kept():
    old = make_side("v1", [["a", "b"], ["b", "a"], ["c"], ["d"]], [["x"]])
    new = make_side("v2", [["b", "a"], ["d", "c"], ["c", "d"], []], [["y"]])
    results = make_results({"t": (old, new)})
    before = results.model_dump_json()
    first = diff_paths(results)
    assert diff_paths(results) == first
    assert results.model_dump_json() == before
    # Which run came first says nothing about the agent.
    assert diff_paths(make_results({"t": (old[::-1], new[::-1])})) == first


# End to end


async def test_run_suite_then_diff_paths(tmp_path: Path):
    @agenttrial.tool
    def check_txn_status() -> str:
        return "failed"

    @agenttrial.tool
    def refund() -> str:
        return "ok"

    @agenttrial.agent(version="v1")
    def careful(messages: list[dict[str, str]]) -> str:
        check_txn_status()
        return refund()

    @agenttrial.agent(version="v2")
    def hasty(messages: list[dict[str, str]]) -> str:
        return refund()

    suite = TestSuite.model_validate(
        {"suite": "s", "tests": [{"id": "pay", "input": "My payment failed", "runs": 3}]}
    )
    async with asyncio.timeout(TIMEOUT):
        results = await run_suite(suite, old=careful, new=hasty, runs_dir=tmp_path / "runs")
    d = diff_paths(results)["pay"]
    assert (d.old_valid, d.new_valid, d.old_errors, d.new_errors) == (3, 3, 0, 0)
    assert d.top_old is not None and d.top_new is not None
    assert d.top_old.model_dump() == stat([CHECK, REFUND], 1, 3)
    assert d.top_new.model_dump() == stat([REFUND], 1, 3)
    # The mean falls from 2 calls to 1, which is a line of its own.
    assert d.notable == [
        "skipped check_txn_status (100% -> 0% of runs)",
        "average tool calls 2.0 -> 1.0",
    ]
    assert d.summary == "skipped check_txn_status"
