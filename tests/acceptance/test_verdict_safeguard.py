"""Acceptance tests for spec 006, rules 16 to 20: the safeguard against judge outages.

A run that fails a check stays a "fail" when the judge errors, but a run that passed its
checks becomes an "error" and is left out. So an outage leaves mostly failures. A label that
could be the outage's doing is withheld: the test is RUN_MORE until it is scored again.
Rule 21, how often the verdict is wrong during an outage, is in tests/stats/test_calibration.py.

Of a `reason`, only what rule 19 promises is tested, in the form of its example: the counts
as "6/14", the label that was withheld, "6 new" for the unjudged runs of each version that has
any, "judge errors", and the advice to score again.
"""

from __future__ import annotations

import asyncio
import itertools
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import agenttrial
from agenttrial import (
    Conversation,
    JudgeResult,
    RunResults,
    ScoreReport,
    TestSuite,
    run_suite,
    score_results,
)

if TYPE_CHECKING:
    from agenttrial import SuiteVerdict, TestVerdict

TIMEOUT = 60  # only reached when something is stuck

Counts = tuple[int, int, int, int]  # old passes, old valid runs, new passes, new valid runs
Pair = tuple[int, int]  # a number of runs of old and of new

R, B, N, M, X = "REGRESSION", "IMPROVEMENT", "NO_CHANGE", "RUN_MORE", "INSUFFICIENT_DATA"
OUTAGE = "judge: APIStatusError: overloaded"


def side_of(
    test_id: str, version: str, passes: int, valid: int, unjudged: int, crashed: int
) -> tuple[list[Conversation], list[dict[str, Any]]]:
    """The runs of one version, and their scores."""
    kinds = (
        ["unjudged"] * unjudged
        + ["crashed"] * crashed
        + ["fail"] * (valid - passes)
        + ["pass"] * passes
    )
    runs, scores = [], []
    for index, kind in enumerate(kinds):
        # Errors are never part of a mean, whatever they cost.
        cost = 0.01 * (index % 3 + 1) if kind in ("pass", "fail") else 99
        runs.append(
            Conversation.model_validate(
                {
                    "id": f"{test_id}-{version}-{index}",
                    "agent_version": version,
                    "test_id": test_id,
                    "run_index": index,
                    "turns": [{"role": "user", "text": "help me"}],
                    "outcome": {
                        "ended_by": "error" if kind == "crashed" else "agent",
                        "error": "BotError: boom" if kind == "crashed" else None,
                    },
                    "cost_usd": cost,
                }
            )
        )
        scores.append(
            {
                "test_id": test_id,
                "version": version,
                "run_index": index,
                "status": kind if kind in ("pass", "fail") else "error",
                "checks": [],
                "error": {"unjudged": OUTAGE, "crashed": "BotError: boom"}.get(kind),
            }
        )
    return runs, scores


def make_input(tests: dict[str, tuple[Counts, Pair, Pair]]) -> tuple[RunResults, ScoreReport]:
    """Results and scores with these counts, unjudged runs and crashed runs for each test."""
    results: dict[str, Any] = {}
    scores: dict[str, Any] = {}
    for test_id, (counts, unjudged, crashed) in tests.items():
        old = side_of(test_id, "v1", *counts[:2], unjudged[0], crashed[0])
        new = side_of(test_id, "v2", *counts[2:], unjudged[1], crashed[1])
        results[test_id] = {"test_id": test_id, "old": old[0], "new": new[0]}
        scores[test_id] = {"test_id": test_id, "old": old[1], "new": new[1]}
    now = datetime.now(UTC)
    return (
        RunResults.model_validate(
            {
                "run_id": "r",
                "started_at": now,
                "finished_at": now,
                "old_version": "v1",
                "new_version": "v2",
                "tests": results,
                "total_cost_usd": 0,
                "stopped_reason": None,
            }
        ),
        ScoreReport.model_validate({"tests": scores, "judge_calls": 0, "judge_cache_hits": 0}),
    )


def decide_suite(tests: dict[str, tuple[Counts, Pair, Pair]], **options: Any) -> SuiteVerdict:
    from agenttrial import decide

    return decide(*make_input(tests), **options)


def decide_one(
    counts: Counts,
    unjudged: Pair = (0, 0),
    *,
    crashed: Pair = (0, 0),
    m: int = 1,
    **options: Any,
) -> TestVerdict:
    """The verdict on one of `m` tests. The others have no runs at all, but count."""
    nothing = ((0, 0, 0, 0), (0, 0), (0, 0))
    tests = {"t": (counts, unjudged, crashed)} | {f"empty-{i}": nothing for i in range(1, m)}
    return decide_suite(tests, **options).tests["t"]


def classify(counts: Counts, unjudged: Pair | None = None, **options: Any) -> str:
    from agenttrial.verdict.stats import classify

    settings: dict[str, Any] = {"confidence": 0.95, "margin": 0.20, "min_valid_runs": 5, "tests": 1}
    if unjudged is not None:
        settings |= {"old_unjudged": unjudged[0], "new_unjudged": unjudged[1]}
    return classify(*counts, **settings | options)


def interval(counts: Counts, confidence: float = 0.95) -> tuple[float, float]:
    from agenttrial.verdict.stats import newcombe

    return newcombe(*counts, confidence)


def as_passes(counts: Counts, unjudged: Pair) -> Counts:
    a, m, b, n = counts
    return a + unjudged[0], m + unjudged[0], b + unjudged[1], n + unjudged[1]


def as_fails(counts: Counts, unjudged: Pair) -> Counts:
    a, m, b, n = counts
    return a, m + unjudged[0], b, n + unjudged[1]


def check_withheld_reason(t: TestVerdict, counts: Counts, unjudged: Pair, label: str) -> None:
    """Rule 19: one line that says what was withheld, why, and what to do."""
    reason = t.reason
    assert len(reason.splitlines()) == 1
    assert reason == reason.strip()
    for passes, n in (counts[:2], counts[2:]):
        assert re.search(rf"(?<!\d){passes}/{n}(?!\d)", reason), reason
    [other] = {R, B} - {label}
    assert label in reason, reason
    assert other not in reason, reason
    # "6 new runs", and nothing about a version whose runs were all judged.
    for version, number in zip(("old", "new"), unjudged, strict=True):
        shown = re.findall(rf"(?<![\d./])(\d+) {version}\b", reason)
        assert shown == ([str(number)] if number else []), reason
    assert re.search(r"\bjudge errors?\b", reason), reason
    assert re.search(r"\bscor(e|ing)\b.*\bagain\b", reason, re.IGNORECASE), reason
    # The change isn't confirmed, and more runs wouldn't settle it.
    assert "beyond noise" not in reason, reason
    assert not re.search(r"more runs|runs per version|may settle", reason), reason


def check_plain_reason(t: TestVerdict) -> None:
    """Nothing was withheld, so the reason must not say so."""
    assert len(t.reason.splitlines()) == 1
    assert not re.search(rf"would be|{R}|{B}", t.reason), t.reason
    assert not re.search(r"\bagain\b", t.reason), t.reason


# Rule 16: which runs are unjudged


def test_rule16_unjudged_runs_are_counted_as_errors_and_not_as_valid_runs():
    t = decide_one((15, 18, 10, 12), (2, 6), crashed=(1, 3))
    assert (t.old.unjudged, t.new.unjudged) == (2, 6)
    assert (t.old.errors, t.new.errors) == (3, 9)
    assert (t.old.passes, t.old.valid_runs) == (15, 18)
    assert (t.new.passes, t.new.valid_runs) == (10, 12)
    assert (t.old.pass_rate, t.new.pass_rate) == pytest.approx((15 / 18, 10 / 12))
    assert (t.old.error_rate, t.new.error_rate) == pytest.approx((3 / 21, 9 / 21))


def test_rule16_no_errors_are_0_unjudged_runs():
    t = decide_one((20, 20, 0, 0))
    assert (t.old.unjudged, t.new.unjudged) == (0, 0)


def test_rule16_a_crash_is_not_unjudged_whatever_its_error_says():
    results, scores = make_input({"t": ((17, 20, 6, 14), (0, 0), (0, 6))})
    for run, score in zip(results.tests["t"].new, scores.tests["t"].new, strict=True):
        if run.errored:
            run.outcome.error = score.error = OUTAGE
    t = agenttrial.decide(results, scores).tests["t"]
    assert (t.new.errors, t.new.unjudged) == (6, 0)
    # The same counts with 6 unjudged runs would not be a REGRESSION.
    assert t.label == R


@pytest.mark.parametrize("error", ["TimeoutError: too slow", None], ids=["other text", "no text"])
@pytest.mark.parametrize("ended_by", ["user", "agent", "max_turns"])
def test_rule16_the_status_and_the_conversation_decide_not_the_text(
    ended_by: str, error: str | None
):
    results, scores = make_input({"t": ((17, 20, 6, 14), (0, 6), (0, 0))})
    data = results.model_dump()
    for run in data["tests"]["t"]["new"]:
        run["outcome"]["ended_by"] = ended_by
    for score in scores.tests["t"].new:
        score.error = error if score.status == "error" else None
    t = agenttrial.decide(RunResults.model_validate(data), scores).tests["t"]
    assert (t.new.errors, t.new.unjudged) == (6, 6)
    assert t.label == M


def test_rule16_a_failed_run_is_not_unjudged_although_its_judge_errored():
    # Rule 13: the failed check decides, and the judge's error is only recorded.
    results, scores = make_input({"t": ((17, 20, 6, 20), (0, 0), (0, 0))})
    for score in scores.tests["t"].new:
        if score.status == "fail":
            score.error = OUTAGE
    t = agenttrial.decide(results, scores).tests["t"]
    assert (t.new.valid_runs, t.new.errors, t.new.unjudged) == (20, 0, 0)
    assert t.label == R


# Rules 17 and 18: which labels are withheld, and which are kept

WITHHELD: list[tuple[Counts, Pair, dict[str, Any], str]] = [
    # An outage of the new version. The first is the example of rule 19.
    ((17, 20, 6, 14), (0, 6), {}, R),
    ((5, 5, 2, 5), (0, 1), {}, R),
    ((48, 60, 0, 12), (0, 48), {}, R),
    # Both. The old version's runs count as passes too, but are too few to save it.
    ((15, 16, 9, 14), (4, 6), {}, R),
    # Rule 4 would make this NO_CHANGE: the interval is -0.096 to -0.002.
    ((360, 400, 315, 370), (0, 30), {}, R),
    # An IMPROVEMENT that doesn't hold with the unjudged runs as passes...
    ((6, 14, 17, 20), (6, 0), {}, B),
    ((0, 12, 48, 60), (48, 0), {}, B),
    ((0, 14, 6, 16), (6, 4), {}, B),
    # ...and one that doesn't hold with them as fails.
    ((11, 20, 14, 14), (0, 6), {}, B),
    ((10, 15, 15, 15), (5, 5), {}, B),
    # These hold at 95%, but not at the 98.3% that 3 tests ask for.
    ((14, 20, 1, 14), (0, 6), {"m": 3}, R),
    ((1, 14, 14, 20), (6, 0), {"m": 3}, B),  # as passes
    ((1, 20, 7, 14), (0, 6), {"m": 3}, B),  # as fails
    # The settings count here as well.
    ((14, 20, 1, 14), (0, 6), {"confidence": 0.985}, R),
    ((2, 2, 0, 2), (0, 8), {"min_valid_runs": 2, "confidence": 0.7}, R),
]
KEPT: list[tuple[Counts, Pair, dict[str, Any], str]] = [
    ((19, 20, 10, 18), (0, 2), {}, R),
    ((57, 60, 0, 30), (0, 30), {}, R),
    ((9, 9, 2, 6), (11, 0), {}, R),
    # The new version's runs alone would take it away: those of old count as well.
    ((14, 14, 11, 16), (6, 4), {}, R),
    ((10, 18, 19, 20), (2, 0), {}, B),
    ((0, 15, 15, 19), (0, 1), {}, B),
    ((0, 15, 8, 15), (5, 5), {}, B),
    # Not at the 98.3% of 3 tests, but nothing is corrected here.
    ((14, 20, 1, 14), (0, 6), {}, R),
    ((14, 20, 1, 14), (0, 6), {"m": 3, "correction": "none"}, R),
    ((1, 14, 14, 20), (6, 0), {"m": 3, "correction": "none"}, B),
    ((1, 20, 7, 14), (0, 6), {"m": 3, "correction": "none"}, B),
    ((17, 20, 6, 14), (0, 6), {"confidence": 0.90}, R),
]


@pytest.mark.parametrize(("counts", "unjudged", "options", "label"), WITHHELD, ids=str)
def test_rules17_to_19_a_label_that_the_outage_may_have_caused_is_withheld(
    counts: Counts, unjudged: Pair, options: dict[str, Any], label: str
):
    # As crashes, the same runs change nothing.
    assert decide_one(counts, crashed=unjudged, **options).label == label
    t = decide_one(counts, unjudged, **options)
    assert t.label == M
    assert t.runs_needed is None
    assert (t.old.unjudged, t.new.unjudged) == unjudged
    check_withheld_reason(t, counts, unjudged, label)


@pytest.mark.parametrize(("counts", "unjudged", "options", "label"), KEPT, ids=str)
def test_rules17_and_18_a_label_that_holds_either_way_is_kept(
    counts: Counts, unjudged: Pair, options: dict[str, Any], label: str
):
    t = decide_one(counts, unjudged, **options)
    assert t.label == label
    assert t.runs_needed is None
    assert (t.old.unjudged, t.new.unjudged) == unjudged
    check_plain_reason(t)
    assert "beyond noise" in t.reason


def test_rule18_an_improvement_needs_both_conditions():
    # Each case fails exactly one of them, so an engine that drops either is caught.
    for counts, unjudged, passes_hold, fails_hold in [
        ((6, 14, 17, 20), (6, 0), False, True),
        ((11, 20, 14, 14), (0, 6), True, False),
        ((10, 18, 19, 20), (2, 0), True, True),
    ]:
        assert interval(counts)[0] > 0
        assert (interval(as_passes(counts, unjudged))[0] > 0) is passes_hold
        assert (interval(as_fails(counts, unjudged))[0] > 0) is fails_hold
        expected = B if passes_hold and fails_hold else M
        assert classify(counts, unjudged) == expected


def test_rule19_the_example_by_calculation():
    counts, unjudged = (17, 20, 6, 14), (0, 6)
    t = decide_one(counts, unjudged)
    assert t.label == M
    # Newcombe intervals from 50-digit arithmetic: 6/14, and 12/20 with the 6 as passes.
    assert interval(counts) == pytest.approx((-0.657342, -0.098075), abs=1e-6)
    assert interval(as_passes(counts, unjudged)) == pytest.approx((-0.484690, 0.027682), abs=1e-6)
    check_withheld_reason(t, counts, unjudged, R)


# Rule 19: the reason, and the suite


def test_rule19_the_reason_names_both_versions_if_both_have_unjudged_runs():
    t = decide_one((15, 16, 9, 14), (4, 6))
    assert re.search(r"\b6 new\b", t.reason), t.reason
    assert re.search(r"\b4 old\b", t.reason), t.reason


def test_rule19_crashed_runs_are_not_counted_in_the_reason():
    t = decide_one((17, 20, 6, 14), (0, 6), crashed=(4, 3))
    assert (t.label, t.new.errors, t.new.unjudged) == (M, 9, 6)
    check_withheld_reason(t, (17, 20, 6, 14), (0, 6), R)


@pytest.mark.parametrize(
    ("counts", "label"),
    [((15, 20, 13, 15), N), ((15, 20, 9, 15), M), ((20, 20, 20, 20), N)],
    ids=str,
)
def test_rule19_other_labels_are_explained_as_before(counts: Counts, label: str):
    before = decide_one(counts, crashed=(0, 5))
    t = decide_one(counts, (0, 5))
    assert t.new.unjudged == 5
    assert before.label == t.label == label
    # An ordinary RUN_MORE still says how many runs are needed.
    assert t.runs_needed == before.runs_needed
    assert (t.runs_needed is not None) == (label == M)
    check_plain_reason(t)


def test_rule19_a_label_that_only_the_correction_takes_away_is_not_the_safeguards_doing():
    # 19/20 to 11/20 is a REGRESSION alone, but not among 50 tests, outage or not.
    t = decide_one((19, 20, 11, 20), (0, 9), m=50)
    assert (t.label, t.new.unjudged) == (M, 9)
    assert t.runs_needed == 21
    check_plain_reason(t)


def test_rule19_the_suite_has_no_regression():
    outage = ((17, 20, 6, 14), (0, 6), (0, 0))
    false_gain = ((6, 14, 17, 20), (6, 0), (0, 0))
    verdict = decide_suite({"a": outage, "b": false_gain}, correction="none")
    assert verdict.counts == {R: 0, B: 0, N: 0, M: 2, X: 0}
    assert verdict.has_regression is False
    assert verdict.has_run_more is True
    assert verdict.has_insufficient_data is False


def test_rule19_a_real_regression_next_to_an_outage_is_still_reported():
    outage = ((17, 20, 6, 14), (0, 6), (0, 0))
    real = ((20, 20, 4, 18), (0, 2), (0, 0))
    verdict = decide_suite({"a": outage, "b": real}, correction="none")
    assert {test_id: t.label for test_id, t in verdict.tests.items()} == {"a": M, "b": R}
    assert verdict.counts == {R: 1, B: 0, N: 0, M: 1, X: 0}
    assert verdict.has_regression is True


# Rule 20: the limits of the safeguard


@pytest.mark.parametrize(
    ("counts", "unjudged"),
    [
        ((17, 20, 0, 0), (0, 20)),  # nothing failed, and nothing was judged
        ((0, 0, 17, 20), (20, 0)),
        ((0, 0, 0, 0), (20, 20)),
        ((17, 20, 0, 4), (0, 16)),  # unjudged runs don't count towards the minimum
        ((0, 4, 17, 20), (16, 0)),
    ],
    ids=str,
)
def test_rule20_too_little_data_comes_first(counts: Counts, unjudged: Pair):
    t = decide_one(counts, unjudged)
    assert t.label == X
    assert t.runs_needed is None
    assert (t.old.unjudged, t.new.unjudged) == unjudged
    assert (t.old.valid_runs, t.new.valid_runs) == (counts[1], counts[3])
    assert classify(counts, unjudged) == X
    check_plain_reason(t)


@pytest.mark.parametrize(
    ("counts", "unjudged"),
    [
        ((17, 20, 6, 14), (0, 6)),
        ((6, 14, 17, 20), (6, 0)),
        ((15, 16, 9, 14), (4, 6)),
        ((19, 20, 10, 18), (0, 2)),
        ((15, 20, 13, 15), (0, 5)),
        ((17, 20, 0, 4), (0, 16)),
        ((17, 20, 0, 0), (0, 20)),
    ],
    ids=str,
)
def test_rule20_only_the_label_and_its_explanation_change(counts: Counts, unjudged: Pair):
    # Crashes are errors too, but not unjudged. Every other number must be the same.
    t = decide_one(counts, unjudged, m=2).model_dump()
    plain = decide_one(counts, crashed=unjudged, m=2).model_dump()
    assert (t["old"].pop("unjudged"), t["new"].pop("unjudged")) == unjudged
    assert (plain["old"].pop("unjudged"), plain["new"].pop("unjudged")) == (0, 0)
    for verdict in (t, plain):
        for name in ("label", "reason", "runs_needed"):
            del verdict[name]
    assert t == plain
    assert {"diff", "ci_low", "ci_high", "adjusted_ci_low", "error_warning"} <= t.keys()


GRID: list[Counts] = [
    (old, old_n, new, new_n)
    for old_n, new_n in [(4, 6), (5, 5), (5, 8), (9, 6), (12, 12), (20, 14)]
    for old in range(old_n + 1)
    for new in range(new_n + 1)
]


@pytest.mark.parametrize("tests", [1, 3, 50])
def test_rule20_without_unjudged_runs_nothing_changes(tests: int):
    found = {counts: classify(counts, (0, 0), tests=tests) for counts in GRID}
    assert found == {counts: classify(counts, tests=tests) for counts in GRID}
    assert set(found.values()) == {R, B, N, M, X}


@pytest.mark.parametrize("tests", [1, 3, 50])
@pytest.mark.parametrize("unjudged", [(0, 1), (0, 6), (1, 0), (6, 0), (3, 5), (40, 40)], ids=str)
def test_rules17_to_20_follow_from_the_intervals(unjudged: Pair, tests: int):
    level = 1 - (1 - 0.95) / tests
    withheld = kept = 0
    for counts in GRID:
        before, now = classify(counts, tests=tests), classify(counts, unjudged, tests=tests)
        if before not in (R, B):
            assert now == before, counts  # nothing is ever made a REGRESSION or IMPROVEMENT
            continue
        passes = interval(as_passes(counts, unjudged), level)
        fails = interval(as_fails(counts, unjudged), level)
        holds = passes[1] < 0 if before == R else passes[0] > 0 and fails[0] > 0
        assert now == (before if holds else M), counts
        withheld += not holds
        kept += holds
    assert withheld > 0
    assert kept > 0


@pytest.mark.parametrize("correction", ["none", "bonferroni"])
def test_rule20_decide_and_classify_agree(correction: str):
    pairs = [(0, 0), (0, 4), (4, 0), (2, 5)]
    # The extreme counts, so that some labels survive the correction for this many tests.
    grid = [
        (counts, unjudged)
        for counts in GRID
        if counts[1] in (4, 12, 20) and counts[0] % 4 == 0 and counts[2] % 3 == 0
        for unjudged in pairs
    ]
    tests = {str(i): (counts, unjudged, (i % 2, 0)) for i, (counts, unjudged) in enumerate(grid)}
    verdict = decide_suite(tests, correction=correction)
    m = len(grid) if correction == "bonferroni" else 1
    changed = 0
    for i, (counts, unjudged) in enumerate(grid):
        t = verdict.tests[str(i)]
        assert t.label == classify(counts, unjudged, tests=m), (counts, unjudged)
        withheld = t.label != classify(counts, tests=m)
        assert (t.runs_needed is not None) == (t.label == M and not withheld)
        changed += withheld
    assert changed > 0


# End to end


class Judge:
    """Passes everything, unless the version's calls are down."""

    identity = "fake-judge-1"

    def __init__(self, down: str | None = None) -> None:
        self.down = down

    async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
        if conversation.agent_version == self.down:
            raise ConnectionError("overloaded")
        return JudgeResult(passed=True, reason="polite")


@pytest.mark.parametrize(
    ("good_runs", "during", "after"),
    [((48, 48), M, N), ((57, 30), R, R)],
    ids=["identical versions", "a real drop"],
)
async def test_an_outage_and_scoring_again_with_the_cache(
    tmp_path: Path, good_runs: Pair, during: str, after: str
):
    """The judge is down for every run of the new version, then works again."""

    def make_agent(version: str, good: int) -> Any:
        made = itertools.count()

        @agenttrial.agent(version=version)
        async def agent(messages: list[dict[str, Any]]) -> str:
            number = next(made)
            # No two runs are the same, so each needs its own answer from the judge.
            return f"I refunded order {number}" if number < good else f"No idea, {number}"

        return agent

    expect = {"reply_contains": ["refunded"]}
    test = {"id": "t", "input": "help", "expect": expect, "judge": "Polite?"}
    suite = TestSuite.model_validate({"suite": "s", "defaults": {"runs": 60}, "tests": [test]})
    old, new = make_agent("v1", good_runs[0]), make_agent("v2", good_runs[1])
    cache = tmp_path / "cache"
    async with asyncio.timeout(TIMEOUT):
        results = await run_suite(suite, old=old, new=new, runs_dir=tmp_path / "runs")
        outage = await score_results(results, suite, judge=Judge(down="v2"), cache_dir=cache)
        again = await score_results(results, suite, judge=Judge(), cache_dir=cache)
        healthy = await score_results(results, suite, judge=Judge(), cache_dir=tmp_path / "other")

    verdict = agenttrial.decide(results, outage)
    t = verdict.tests["t"]
    assert t.label == during
    # Only the runs that failed their check are left, and the others wait for the judge.
    counts = (good_runs[0], 60, 0, 60 - good_runs[1])
    assert (t.old.passes, t.old.valid_runs, t.new.passes, t.new.valid_runs) == counts
    assert (t.old.unjudged, t.new.unjudged) == (0, good_runs[1])
    assert t.new.errors == good_runs[1]
    assert verdict.has_regression is (during == R)
    if during == M:
        assert t.runs_needed is None
        check_withheld_reason(t, counts, (0, good_runs[1]), R)

    # Scoring again asks only for the new version's runs, and settles it.
    assert (again.judge_calls, again.judge_cache_hits) == (60, 60)
    t = agenttrial.decide(results, again).tests["t"]
    assert t == agenttrial.decide(results, healthy).tests["t"]
    assert t.label == after
    assert (t.old.unjudged, t.new.unjudged) == (0, 0)
    assert (t.new.passes, t.new.valid_runs) == (good_runs[1], 60)
