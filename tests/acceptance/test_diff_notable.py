"""Acceptance tests for spec 007, rules 4 and 5: the plain-English lines about what changed,
and the summary, which is the first of them shortened to its action. Without any, it says
whether the most common path changed (spec 009, rule 6).

`diff_paths` is imported inside a helper: until it exists, each test fails by itself. The
paths, ops and rates behind the lines are tested in test_diff_paths.py.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest

from agenttrial import RunResults

if TYPE_CHECKING:
    from agenttrial import PathDiff

ToolPath = list[str]


def make_run(path: ToolPath, version: str, index: int) -> dict[str, Any]:
    calls = [{"name": name} for name in path]
    return {
        "id": f"{version}-{index}",
        "agent_version": version,
        "test_id": "t",
        "run_index": index,
        "turns": [{"role": "user", "text": "help me"}, {"role": "agent", "tool_calls": calls}],
        "outcome": {"ended_by": "agent"},
    }


def make_results(old: list[ToolPath], new: list[ToolPath]) -> RunResults:
    now = datetime.now(UTC)
    runs = {
        "old": [make_run(path, "v1", i) for i, path in enumerate(old)],
        "new": [make_run(path, "v2", i) for i, path in enumerate(new)],
    }
    return RunResults.model_validate(
        {
            "run_id": "r",
            "started_at": now,
            "finished_at": now,
            "old_version": "v1",
            "new_version": "v2",
            "tests": {"t": {"test_id": "t", **runs}},
            "total_cost_usd": 0,
            "stopped_reason": None,
        }
    )


def diff_one(old: list[ToolPath], new: list[ToolPath], **options: Any) -> PathDiff:
    from agenttrial import diff_paths

    return diff_paths(make_results(old, new), **options)["t"]


def using(tool: str, count: int, total: int) -> list[ToolPath]:
    """This many runs that call only this tool, and the rest that call nothing."""
    return [[tool]] * count + [[]] * (total - count)


# Rule 4: tools that are used less or more often


@pytest.mark.parametrize(
    ("old", "new", "line"),
    [
        ((19, 20), (2, 20), "skipped pay (95% -> 10% of runs)"),
        ((9, 10), (5, 10), "skipped pay (90% -> 50% of runs)"),
        ((0, 10), (4, 10), "new tool pay (0% -> 40% of runs)"),
        ((2, 10), (7, 10), "calls pay more often (20% -> 70% of runs)"),
        ((1, 3), (2, 3), "calls pay more often (33% -> 67% of runs)"),
        # Shown as 0%, but the tool is not new.
        ((1, 300), (5, 10), "calls pay more often (0% -> 50% of runs)"),
    ],
    ids=["skipped", "still in half", "new", "more often", "rounded", "rare is not new"],
)
def test_rule4_tool_rate_lines(old: tuple[int, int], new: tuple[int, int], line: str):
    assert diff_one(using("pay", *old), using("pay", *new)).notable == [line]


@pytest.mark.parametrize(
    ("old", "new", "options", "is_notable"),
    [
        (7, 4, {}, True),  # 0.4 - 0.7 is -0.29999999999999993
        (4, 7, {}, True),
        (6, 4, {}, False),
        (0, 2, {}, False),
        (8, 7, {"min_rate_change": 0.1}, True),  # 0.7 - 0.8 is -0.10000000000000009
        (9, 8, {"min_rate_change": 0.1}, True),  # 0.8 - 0.9 is -0.09999999999999998
        (7, 4, {"min_rate_change": 0.31}, False),
        (5, 4, {"min_rate_change": 0}, True),
        (5, 5, {"min_rate_change": 0}, False),
        (9, 0, {"min_rate_change": 1}, False),
    ],
)
def test_rule4_threshold_is_exact(old: int, new: int, options: dict[str, Any], is_notable: bool):
    d = diff_one(using("pay", old, 10), using("pay", new, 10), **options)
    assert len(d.notable) == is_notable


# Rule 4: tools that changed places


@pytest.mark.parametrize(
    ("old", "new", "lines"),
    [
        ("ab", "ba", ["now calls b before a"]),
        ("abc", "cab", ["now calls c before a", "now calls c before b"]),
        ("abc", "cba", ["now calls c before b", "now calls c before a", "now calls b before a"]),
        # Only the first call of a tool counts.
        ("abb", "aba", []),
        ("aba", "baa", ["now calls b before a"]),
    ],
)
def test_rule4_order_flips(old: str, new: str, lines: list[str]):
    # Every letter is a tool. No rate changed, so the threshold cannot matter.
    for min_rate_change in (0, 1):
        d = diff_one([list(old)], [list(new)], min_rate_change=min_rate_change)
        assert d.notable == lines


def test_rule4_order_flips_need_the_top_paths():
    # A few runs in the other order are not a flip.
    old = [["a", "b"]] * 3 + [["b", "a"]] * 2
    new = [["a", "b"]] * 2 + [["b", "a"]] * 2 + [["a", "b"]]
    assert diff_one(old, new).notable == []


# Rule 4: the average number of calls


@pytest.mark.parametrize(
    ("old", "new", "lines"),
    [
        ([2] * 5, [3, 3, 3, 4, 4], ["average tool calls 2.0 -> 3.4"]),
        ([3], [2], ["average tool calls 3.0 -> 2.0"]),
        # 5/3 -> 8/3 is exactly 1, but 0.9999999999999998 in floats.
        ([1, 2, 2], [2, 3, 3], ["average tool calls 1.7 -> 2.7"]),
        # 2.96 is shown as 3.0, but the change is less than 1.
        ([2] * 25, [2] + [3] * 24, []),
    ],
    ids=["more", "exactly one less", "thirds", "just under one"],
)
def test_rule4_average_tool_calls(old: list[int], new: list[int], lines: list[str]):
    d = diff_one([["look"] * n for n in old], [["look"] * n for n in new], min_rate_change=1)
    assert d.notable == lines


def test_rule4_lines_come_in_order():
    # "less" changes most, then "gone" and "more" by the same, and "c" not enough.
    old = [["a", "b", "gone", "less"]] * 6 + [["a", "b", "less"]] * 4
    new = [["b", "a", "more", "more", "more", "more", "more"]] * 6 + [["b", "a", "c"]] * 2
    new += [["b", "a"]] * 2
    assert diff_one(old, new).notable == [
        "skipped less (100% -> 0% of runs)",
        "skipped gone (60% -> 0% of runs)",
        "new tool more (0% -> 60% of runs)",
        "now calls b before a",
        "average tool calls 3.6 -> 5.2",
    ]


# Rule 5: the summary


@pytest.mark.parametrize(
    ("old", "new", "summary"),
    [
        ([["a"]], [["b"]], "skipped a"),
        (using("a", 0, 2), using("a", 1, 2), "new tool a"),
        (using("a", 1, 3), using("a", 2, 3), "calls a more often"),
        ([["a", "b"]], [["b", "a"]], "now calls b before a"),
        ([["a"] * 2] * 5, [["a"] * 3] * 3 + [["a"] * 4] * 2, "average tool calls 2.0 -> 3.4"),
    ],
    ids=["skipped", "new", "more often", "flip", "average"],
)
def test_rule5_summary_is_the_action_of_the_first_line(
    old: list[ToolPath], new: list[ToolPath], summary: str
):
    assert diff_one(old, new).summary == summary


@pytest.mark.parametrize("tool", ["a (b) c", "a -> b", "pay (95% -> 10% of runs)", "x more often"])
def test_rule5_summary_keeps_odd_tool_names_whole(tool: str):
    nothing, half, always = using(tool, 0, 2), using(tool, 1, 2), using(tool, 2, 2)
    assert diff_one(always, nothing).summary == f"skipped {tool}"
    assert diff_one(nothing, always).summary == f"new tool {tool}"
    assert diff_one(half, always).summary == f"calls {tool} more often"
    assert diff_one([[tool, "z"]], [["z", tool]]).summary == f"now calls z before {tool}"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ([["a"]], [["a"]]),
        ([[]], [[]]),
        # Other paths became more common, but not the most common one.
        ([["a"]] * 9 + [["a", "b"]], [["a"]] * 7 + [["a", "b"]] * 3),
    ],
    ids=["same runs", "no tool calls", "same top path"],
)
def test_rule5_same_path_when_nothing_is_notable(old: list[ToolPath], new: list[ToolPath]):
    d = diff_one(old, new)
    assert (d.notable, d.summary) == ([], "same path")


# Spec 009, rule 6. That a notable line wins is shown by the tests above: the top paths
# differ in most of them.
@pytest.mark.parametrize(
    ("old", "new", "options"),
    [
        # "b" only went from 40% to 60%.
        ([["a"]] * 6 + [["a", "b"]] * 4, [["a"]] * 4 + [["a", "b"]] * 6, {}),
        # The same tools at the same rates.
        ([["a"]] * 6 + [["a"] * 2] * 4, [["a"]] * 4 + [["a"] * 2] * 6, {}),
        # One of the paths has no calls, and the change is below the option.
        (using("a", 4, 10), using("a", 8, 10), {"min_rate_change": 0.5}),
        # The top old path wins a tie.
        ([["a"], ["b"]], [["a"], ["b"], ["b"]], {}),
    ],
    ids=["other tools", "one more call", "from no calls", "after a tie"],
)
def test_spec009_rule6_top_path_changed(
    old: list[ToolPath], new: list[ToolPath], options: dict[str, Any]
):
    d = diff_one(old, new, **options)
    assert (d.notable, d.summary) == ([], "top path changed")


# The option


@pytest.mark.parametrize(
    "value", [-0.01, 1.01, float("nan"), float("inf"), True, False, "0.3", None]
)
def test_min_rate_change_must_be_a_number_from_0_to_1(value: Any):
    from agenttrial import diff_paths

    results = make_results([["a"]], [["b"]])
    for given in (results, results.model_copy(update={"tests": {}})):
        with pytest.raises(ValueError, match="min_rate_change"):
            diff_paths(given, min_rate_change=value)
