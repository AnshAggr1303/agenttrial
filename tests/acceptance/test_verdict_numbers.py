"""Acceptance tests for spec 006, rules 8 to 12: the numbers next to the label, the suite,
and what `decide` takes and gives back. One end-to-end test runs the whole pipeline.

`decide` is imported inside a helper: until it exists, each test fails by itself. Labels,
intervals and reasons are tested in test_verdict_labels.py.
"""

from __future__ import annotations

import asyncio
import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import agenttrial
from agenttrial import Conversation, RunResults, ScoreReport, TestSuite, run_suite, score_results

if TYPE_CHECKING:
    from agenttrial import SuiteVerdict, TestVerdict

TIMEOUT = 60  # only reached when something is stuck
LABELS = ["REGRESSION", "IMPROVEMENT", "NO_CHANGE", "RUN_MORE", "INSUFFICIENT_DATA"]


@dataclass
class Run:
    """One run: its score, and what its Conversation reports."""

    status: str = "pass"
    cost: float | None = None
    latency: tuple[int | None, ...] = ()  # of each agent turn
    tools: tuple[int, ...] = ()  # the number of calls in each agent turn
    crashed: bool | None = None  # None: exactly if the status is "error"


Sides = tuple[list[Run], list[Run]]


def runs(passes: int = 0, fails: int = 0, errors: int = 0) -> list[Run]:
    return [Run("error")] * errors + [Run("fail")] * fails + [Run("pass")] * passes


def conversation(run: Run, test_id: str, version: str, run_index: int) -> Conversation:
    crashed = run.status == "error" if run.crashed is None else run.crashed
    turns: list[dict[str, Any]] = [{"role": "user", "text": "help me"}]
    for latency, tools in itertools.zip_longest(run.latency, run.tools):
        calls = [{"name": "look"}] * (tools or 0)
        turns.append({"role": "agent", "latency_ms": latency, "tool_calls": calls})
    return Conversation.model_validate(
        {
            "id": f"{test_id}-{version}-{run_index}",
            "agent_version": version,
            "test_id": test_id,
            "run_index": run_index,
            "turns": turns,
            "outcome": {
                "ended_by": "error" if crashed else "agent",
                "error": "BotError: boom" if crashed else None,
            },
            "cost_usd": run.cost,
        }
    )


def make_input(tests: dict[str, Sides]) -> tuple[RunResults, ScoreReport]:
    results: dict[str, Any] = {}
    scores: dict[str, Any] = {}
    for test_id, sides in tests.items():
        results[test_id] = {"test_id": test_id}
        scores[test_id] = {"test_id": test_id}
        for side, version, made in zip(("old", "new"), ("v1", "v2"), sides, strict=True):
            results[test_id][side] = [
                conversation(run, test_id, version, i) for i, run in enumerate(made)
            ]
            scores[test_id][side] = [
                {
                    "test_id": test_id,
                    "version": version,
                    "run_index": i,
                    "status": run.status,
                    "checks": [],
                    "error": "judge: overloaded" if run.status == "error" else None,
                }
                for i, run in enumerate(made)
            ]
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


def decide(results: RunResults, scores: ScoreReport, **options: Any) -> SuiteVerdict:
    from agenttrial import decide

    return decide(results, scores, **options)


def decide_one(old: list[Run], new: list[Run], **options: Any) -> TestVerdict:
    return decide(*make_input({"t": (old, new)}), **options).tests["t"]


def mixed_input() -> tuple[RunResults, ScoreReport]:
    """One test for each label, also after the correction for 5 tests."""
    paid = [Run("pass", cost=0.5, latency=(100, None), tools=(2,))] * 20
    return make_input(
        {
            "worse": (runs(20), runs(8, 12)),
            "better": (runs(8, 12), runs(20)),
            "same": (paid, paid),
            "unsure": (runs(15, 5), runs(13, 7, errors=9)),
            "broken": (runs(20), runs(errors=20)),
        }
    )


# The names and the models


def test_public_names():
    names = {"SuiteVerdict", "TestVerdict", "decide"}
    assert names <= set(agenttrial.__all__)
    for name in names:
        assert callable(getattr(agenttrial, name))


def test_example_of_the_spec():
    tests = {"refund_failed_payment": (runs(19, 1), runs(11, 9))}
    verdict = decide(*make_input(tests))
    t = verdict.tests["refund_failed_payment"]
    assert t.test_id == "refund_failed_payment"
    assert t.label == "REGRESSION"
    assert (t.old.passes, t.old.valid_runs, t.old.errors) == (19, 20, 0)
    assert (t.new.passes, t.new.valid_runs, t.new.errors) == (11, 20, 0)
    assert (t.old.pass_rate, t.new.pass_rate) == pytest.approx((0.95, 0.55))
    assert t.diff == pytest.approx(-0.40)
    assert (t.ci_low, t.ci_high) == pytest.approx((-0.612, -0.133), abs=0.0005)
    assert t.old.pass_at_k == pytest.approx(0.75)
    assert t.new.pass_at_k == pytest.approx(462 / 15504)
    assert verdict.has_regression is True


def test_version_stats_are_the_exported_model():
    from agenttrial.verdict.models import VersionStats

    t = decide_one(runs(5), runs(5))
    assert isinstance(t.old, VersionStats)
    assert isinstance(t.new, VersionStats)


# Rule 8: pass^k


def test_rule08_the_k_setting():
    old, new = runs(8, 2), runs(3)
    t = decide_one(old, new, k=3)
    assert (t.old.pass_at_k, t.new.pass_at_k) == pytest.approx((56 / 120, 1))
    # The default is 5. It is capped for each version by itself, and errors don't count.
    t = decide_one(old, [*new, *runs(errors=9)])
    assert (t.old.pass_at_k, t.new.pass_at_k) == pytest.approx((56 / 252, 1))
    t = decide_one(old, new, k=10**9)
    assert (t.old.pass_at_k, t.new.pass_at_k) == (0, 1)


# Rule 9: cost, latency and tool calls


def test_rule09_means_and_changes():
    old = [
        Run("pass", cost=0.01, latency=(100, 300), tools=(1, 1)),
        Run("fail", cost=0.03, latency=(200,), tools=(4,)),
    ]
    new = [
        Run("pass", cost=0.02, latency=(150,), tools=()),
        Run("pass", cost=0.05, latency=(50, 100, 100), tools=(1, 0, 1)),
        Run("fail", cost=0.02, latency=(200,), tools=(1,)),
    ]
    t = decide_one(old, new)
    assert (t.old.mean_cost_usd, t.new.mean_cost_usd) == pytest.approx((0.02, 0.03))
    assert (t.old.mean_latency_ms, t.new.mean_latency_ms) == pytest.approx((300, 200))
    assert (t.old.mean_tool_calls, t.new.mean_tool_calls) == pytest.approx((3, 1))
    # As a fraction of old. These are given even with too few runs for a label.
    assert t.label == "INSUFFICIENT_DATA"
    assert t.cost_change == pytest.approx(0.5)
    assert t.latency_change == pytest.approx(-1 / 3)
    assert t.tool_calls_change == pytest.approx(-2 / 3)


def test_rule09_errored_runs_are_left_out():
    wild = Run("error", cost=99, latency=(99_999,), tools=(50,))
    plain = Run("pass", cost=0.02, latency=(100,), tools=(2,))
    t = decide_one([wild, plain, plain], [plain, wild, plain, wild])
    for side in (t.old, t.new):
        assert side.mean_cost_usd == pytest.approx(0.02)
        assert side.mean_latency_ms == pytest.approx(100)
        assert side.mean_tool_calls == pytest.approx(2)
    assert (t.cost_change, t.latency_change, t.tool_calls_change) == (0, 0, 0)


def test_rule09_runs_that_report_nothing_are_left_out_of_that_mean():
    old = [Run(cost=0.02, latency=(100, None)), Run(cost=None, latency=(None, None)), Run()]
    new = [Run(cost=None, latency=(300,)), Run(cost=0.03, latency=()), Run(cost=0.05)]
    t = decide_one(old, new)
    assert (t.old.mean_cost_usd, t.new.mean_cost_usd) == pytest.approx((0.02, 0.04))
    assert (t.old.mean_latency_ms, t.new.mean_latency_ms) == pytest.approx((100, 300))
    assert t.cost_change == pytest.approx(1)
    assert t.latency_change == pytest.approx(2)


def test_rule09_zero_is_a_report():
    zero = Run(cost=0, latency=(0,), tools=(0,))
    some = Run(cost=0.02, latency=(100,), tools=(2,))
    t = decide_one([some, some], [zero, some])
    assert (t.new.mean_cost_usd, t.new.mean_latency_ms) == pytest.approx((0.01, 50))
    assert t.new.mean_tool_calls == pytest.approx(1)
    changes = (t.cost_change, t.latency_change, t.tool_calls_change)
    assert changes == pytest.approx((-0.5, -0.5, -0.5))
    # Down to nothing is a change of -100%; from nothing there is no fraction.
    t = decide_one([some], [zero])
    assert (t.cost_change, t.latency_change, t.tool_calls_change) == (-1, -1, -1)
    t = decide_one([zero], [some])
    assert (t.cost_change, t.latency_change, t.tool_calls_change) == (None, None, None)
    assert (t.old.mean_cost_usd, t.old.mean_latency_ms, t.old.mean_tool_calls) == (0, 0, 0)
    assert t.new.mean_cost_usd == pytest.approx(0.02)


@pytest.mark.parametrize("silent", ["old", "new"])
def test_rule09_one_side_reports_nothing(silent: str):
    some, nothing = [Run(cost=0.02, latency=(100,), tools=(2,))] * 5, [Run()] * 5
    t = decide_one(nothing, some) if silent == "old" else decide_one(some, nothing)
    quiet, loud = (t.old, t.new) if silent == "old" else (t.new, t.old)
    assert (quiet.mean_cost_usd, quiet.mean_latency_ms) == (None, None)
    assert (loud.mean_cost_usd, loud.mean_latency_ms) == pytest.approx((0.02, 100))
    assert (t.cost_change, t.latency_change) == (None, None)
    # Tool calls are always known: no calls are 0 calls.
    assert quiet.mean_tool_calls == 0
    assert t.tool_calls_change == (None if silent == "old" else -1)


# Rule 10: errors


@pytest.mark.parametrize(
    ("old", "new", "warning"),
    [
        (runs(9, errors=1), runs(7, errors=3), True),  # 0.3 - 0.1 is below 0.2 in floats
        (runs(9, errors=1), runs(8, errors=2), False),
        (runs(7, errors=3), runs(9, errors=1), False),  # fewer errors
        (runs(10), runs(8, errors=2), True),
        (runs(100), runs(81, errors=19), False),
        (runs(5), runs(errors=5), True),
        (runs(errors=5), runs(errors=5), False),
        (runs(errors=5), runs(5), False),
        (runs(0, 10), runs(0, 10), False),  # fails are not errors
        (runs(), runs(), False),
    ],
    ids=[
        "0.1 to 0.3",
        "0.1 to 0.2",
        "0.3 to 0.1",
        "0 to 0.2",
        "0 to 0.19",
        "0 to 1",
        "1 to 1",
        "1 to 0",
        "fails",
        "no runs",
    ],
)
def test_rule10_error_warning(old: list[Run], new: list[Run], warning: bool):
    assert decide_one(old, new).error_warning is warning


def test_rule10_error_rate():
    t = decide_one(runs(6, 3, errors=1), runs(errors=4))
    assert (t.old.error_rate, t.new.error_rate) == pytest.approx((0.1, 1))
    t = decide_one(runs(3, 2), runs())
    assert t.old.error_rate == 0
    assert t.new.error_rate is None  # no runs at all


def test_rule10_the_difference_is_compared_exactly():
    # For every old rate, the new rates just below, at and above a difference of 0.2.
    cases = [
        (a, m, b, n)
        for m, n in itertools.product([5, 10, 15, 20], repeat=2)
        for a in range(m)
        for b in range(n + 1)
        if abs(Fraction(b, n) - Fraction(a, m) - Fraction(1, 5)) <= Fraction(1, 15)
    ]
    tests = {
        f"{a}-{m}-{b}-{n}": (runs(m - a, errors=a), runs(n - b, errors=b)) for a, m, b, n in cases
    }
    verdict = decide(*make_input(tests))
    for a, m, b, n in cases:
        expected = Fraction(b, n) - Fraction(a, m) >= Fraction(1, 5)
        assert verdict.tests[f"{a}-{m}-{b}-{n}"].error_warning is expected, (a, m, b, n)


def test_rule10_a_warning_does_not_change_the_label():
    t = decide_one(runs(20), runs(20, errors=20))
    assert t.error_warning is True
    assert t.label == "NO_CHANGE"


@pytest.mark.parametrize("empty", ["old", "new"])
@pytest.mark.parametrize("errors", [0, 5], ids=["no runs", "only errors"])
def test_one_side_without_valid_runs(empty: str, errors: int):
    some, nothing = [Run(cost=0.02, latency=(100,), tools=(2,))] * 5, runs(errors=errors)
    t = decide_one(nothing, some) if empty == "old" else decide_one(some, nothing)
    bad, good = (t.old, t.new) if empty == "old" else (t.new, t.old)
    assert t.label == "INSUFFICIENT_DATA"
    assert (bad.passes, bad.valid_runs, bad.errors) == (0, 0, errors)
    assert (bad.pass_rate, bad.pass_at_k) == (None, None)
    assert (bad.mean_cost_usd, bad.mean_latency_ms, bad.mean_tool_calls) == (None, None, None)
    assert (good.passes, good.valid_runs, good.pass_rate, good.pass_at_k) == (5, 5, 1, 1)
    assert (t.diff, t.ci_low, t.ci_high) == (None, None, None)
    assert (t.adjusted_ci_low, t.adjusted_ci_high, t.runs_needed) == (None, None, None)
    assert (t.cost_change, t.latency_change, t.tool_calls_change) == (None, None, None)


# Rule 11: the suite


def test_rule11_the_suite():
    verdict = decide(*mixed_input())
    assert {test_id: t.label for test_id, t in verdict.tests.items()} == {
        "worse": "REGRESSION",
        "better": "IMPROVEMENT",
        "same": "NO_CHANGE",
        "unsure": "RUN_MORE",
        "broken": "INSUFFICIENT_DATA",
    }
    assert all(t.test_id == test_id for test_id, t in verdict.tests.items())
    assert verdict.counts == dict.fromkeys(LABELS, 1)
    assert verdict.has_regression is True
    assert verdict.has_run_more is True
    assert verdict.has_insufficient_data is True


@pytest.mark.parametrize(
    ("sides", "label"),
    [
        ((runs(20), runs(0, 20)), "REGRESSION"),
        ((runs(0, 20), runs(20)), "IMPROVEMENT"),
        ((runs(20), runs(20)), "NO_CHANGE"),
        ((runs(5), runs(5)), "RUN_MORE"),
        ((runs(4), runs(4)), "INSUFFICIENT_DATA"),
    ],
    ids=LABELS,
)
def test_rule11_every_label_is_counted_also_at_0(sides: Sides, label: str):
    verdict = decide(*make_input({"a": sides, "b": sides}))
    assert verdict.counts == {name: 2 if name == label else 0 for name in LABELS}
    assert verdict.has_regression is (label == "REGRESSION")
    assert verdict.has_run_more is (label == "RUN_MORE")
    assert verdict.has_insufficient_data is (label == "INSUFFICIENT_DATA")


def test_rule11_no_tests_at_all():
    verdict = decide(*make_input({}))
    assert verdict.tests == {}
    assert verdict.counts == dict.fromkeys(LABELS, 0)
    assert verdict.has_regression is False
    assert verdict.has_run_more is False
    assert verdict.has_insufficient_data is False


def test_rule11_the_settings_used():
    given = make_input({"t": (runs(5), runs(5))})
    settings: dict[str, Any] = {
        "confidence": 0.95,
        "margin": 0.20,
        "min_valid_runs": 5,
        "k": 5,
        "correction": "bonferroni",
    }
    verdict = decide(*given)
    assert {name: getattr(verdict, name) for name in settings} == settings
    settings = {
        "confidence": 0.9,
        "margin": 0.1,
        "min_valid_runs": 3,
        "k": 2,
        "correction": "none",
    }
    verdict = decide(*given, **settings)
    assert {name: getattr(verdict, name) for name in settings} == settings


# Rule 12: a pure function


def test_rule12_same_input_same_output():
    first = decide(*mixed_input())
    results, scores = mixed_input()
    assert decide(results, scores) == first
    assert decide(results, scores) == first
    # The order of the tests makes no difference to any of them.
    backwards = results.model_copy(update={"tests": dict(reversed(results.tests.items()))})
    assert decide(backwards, scores).tests == first.tests


def test_rule12_the_input_is_not_changed():
    results, scores = mixed_input()
    before = results.model_copy(deep=True), scores.model_copy(deep=True)
    decide(results, scores)
    assert (results, scores) == before
    assert list(results.tests) == list(before[0].tests)


def test_the_verdict_survives_json():
    from agenttrial import SuiteVerdict

    for given in (mixed_input(), make_input({}), make_input({"t": (runs(), runs())})):
        verdict = decide(*given)
        assert SuiteVerdict.model_validate_json(verdict.model_dump_json()) == verdict


# Input: the settings


@pytest.mark.parametrize("with_tests", [True, False], ids=["tests", "no tests"])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        *(("confidence", v) for v in (0, 1, 0.0, 1.0, -0.5, 1.5, 95)),
        *(("confidence", v) for v in (float("nan"), float("inf"), "0.95", None, True)),
        *(("margin", v) for v in (0, 0.0, -0.2, 1.0001, 20)),
        *(("margin", v) for v in (float("nan"), float("inf"), "0.2", None)),
        *(("min_valid_runs", v) for v in (0, -1, 2.5, 5.0, float("nan"), "5", None, True)),
        *(("k", v) for v in (0, -1, 2.5, 5.0, float("nan"), "5", None, True)),
        *(("correction", v) for v in ("", "Bonferroni", "holm", None, False, 1, ["none"])),
    ],
    ids=repr,
)
def test_invalid_settings(name: str, value: Any, with_tests: bool):
    given = make_input({"t": (runs(5), runs(5))} if with_tests else {})
    decide(*given)
    with pytest.raises(ValueError, match=name):
        decide(*given, **{name: value})


def test_settings_at_their_limits():
    given = make_input({"t": (runs(5), runs(5))})
    for confidence in (1e-6, 0.5, 0.999999):
        assert decide(*given, confidence=confidence).confidence == confidence
    assert decide(*given, margin=1).margin == 1
    assert decide(*given, margin=1e-6).margin == 1e-6
    assert decide(*given, min_valid_runs=1, k=1).tests["t"].old.pass_at_k == 1


# Input: the scores must be those of the results


def change_run(**fields: Any) -> Callable[[ScoreReport], None]:
    def change(scores: ScoreReport) -> None:
        side = scores.tests["faulty"].new
        side[2] = side[2].model_copy(update=fields)

    return change


def missing_run(scores: ScoreReport) -> None:
    del scores.tests["faulty"].new[2]


def extra_run(scores: ScoreReport) -> None:
    side = scores.tests["faulty"].old
    side.append(side[-1].model_copy(update={"run_index": len(side)}))


def repeated_run(scores: ScoreReport) -> None:
    side = scores.tests["faulty"].old
    side.append(side[-1])


def no_scores(scores: ScoreReport) -> None:
    scores.tests["faulty"].old.clear()


def swapped_versions(scores: ScoreReport) -> None:
    faulty = scores.tests["faulty"]
    faulty.old, faulty.new = faulty.new, faulty.old


def missing_test(scores: ScoreReport) -> None:
    del scores.tests["faulty"]


@pytest.mark.parametrize(
    "change",
    [
        missing_run,
        extra_run,
        repeated_run,
        no_scores,
        swapped_versions,
        missing_test,
        change_run(run_index=7),
        change_run(run_index=1),
        change_run(version="v1"),
        change_run(version="v3"),
        change_run(test_id="good"),
    ],
    ids=[
        "missing run",
        "extra run",
        "repeated run",
        "no scores",
        "swapped versions",
        "missing test",
        "unknown run number",
        "run number twice",
        "version of the other side",
        "unknown version",
        "other test",
    ],
)
def test_scores_that_do_not_match_the_results(change: Callable[[ScoreReport], None]):
    side = runs(5)
    results, scores = make_input({"good": (side, side), "faulty": (side, side)})
    decide(results, scores)
    change(scores)
    with pytest.raises(ValueError, match="faulty"):
        decide(results, scores)


def test_scores_for_a_test_without_results():
    side = runs(5)
    results, scores = make_input({"good": (side, side), "faulty": (side, side)})
    del results.tests["faulty"]
    with pytest.raises(ValueError, match="faulty"):
        decide(results, scores)


def test_gaps_in_the_run_numbers_are_fine():
    # A cancelled suite leaves them.
    side = [Run(cost=c) for c in (1, 2, 3, 4, 5, 6, 7)]
    results, scores = make_input({"t": (side, side)})
    for index in (4, 1):
        del results.tests["t"].old[index]
        del scores.tests["t"].old[index]
    t = decide(results, scores).tests["t"]
    assert (t.old.valid_runs, t.new.valid_runs) == (5, 7)
    assert t.old.mean_cost_usd == pytest.approx((1 + 3 + 4 + 6 + 7) / 5)


def test_runs_and_scores_are_matched_by_run_number():
    # Not by position: score_results sorts the runs, whatever their order was.
    old = [Run("error", cost=100), Run(cost=1), Run(cost=1), Run("error", cost=100), Run(cost=1)]
    results, scores = make_input({"t": (old, [Run(cost=1)] * 5)})
    results.tests["t"].old.sort(key=lambda run: run.cost_usd or 0)
    t = decide(results, scores).tests["t"]
    assert (t.old.valid_runs, t.old.errors) == (3, 2)
    assert t.old.mean_cost_usd == 1


def test_the_status_alone_decides_what_is_valid():
    # A judge error in a conversation that went well, and the other way round.
    judge_failed = Run("error", cost=100, crashed=False)
    counted = Run("pass", cost=1, crashed=True)
    t = decide_one([judge_failed] * 3 + [counted] * 6, [Run(cost=1)] * 6)
    assert (t.old.passes, t.old.valid_runs, t.old.errors) == (6, 6, 3)
    assert t.old.error_rate == pytest.approx(1 / 3)
    assert t.old.mean_cost_usd == 1


# End to end


async def test_run_suite_then_score_results_then_decide(tmp_path: Path):
    """v2 answers wrongly in 9 of 20 good runs and crashes in 5 more, for one of two tests."""

    @agenttrial.tool
    def refund(amount: int) -> bool:
        return True

    @agenttrial.agent(version="v1")
    async def old(messages: list[dict[str, Any]]) -> str:
        refund(amount=1500)
        return "I refunded Rs 1500"

    made = itertools.count()

    @agenttrial.agent(version="v2")
    async def new(messages: list[dict[str, Any]]) -> str:
        if messages[-1]["text"] == "hello":
            return "I refunded nothing"
        number = next(made)
        if number % 5 == 0:
            raise RuntimeError("payments are down")
        refund(amount=1500)
        refund(amount=1500)
        # The crashes are 0, 5, 10, 15 and 20, so 9 of the runs below 12 are left.
        return "No idea" if number < 12 else "I refunded Rs 1500"

    expect = {"reply_contains": ["refunded"]}
    suite = TestSuite.model_validate(
        {
            "suite": "s",
            "defaults": {"runs": 25},
            "tests": [
                {"id": "refund", "input": "my payment failed", "expect": expect},
                {"id": "greet", "input": "hello", "expect": expect},
            ],
        }
    )
    async with asyncio.timeout(TIMEOUT):
        results = await run_suite(suite, old=old, new=new, runs_dir=tmp_path / "runs")
        scores = await score_results(results, suite, cache_dir=tmp_path / "cache")
    verdict = decide(results, scores)

    t = verdict.tests["refund"]
    assert (t.old.passes, t.old.valid_runs, t.old.errors) == (25, 25, 0)
    assert (t.new.passes, t.new.valid_runs, t.new.errors) == (11, 20, 5)
    assert t.label == "REGRESSION"
    assert t.diff == pytest.approx(-0.45)
    assert t.error_warning is True  # 0.2 against 0
    assert re.search(r"(?<!\d)11/20(?!\d)", t.reason)
    assert re.search(r"(?<!\d)25/25(?!\d)", t.reason)
    assert (t.old.mean_tool_calls, t.new.mean_tool_calls) == (1, 2)
    assert t.tool_calls_change == pytest.approx(1)
    assert t.cost_change is None  # these agents report no cost

    greet = verdict.tests["greet"]
    assert greet.label == "NO_CHANGE"
    assert greet.tool_calls_change == -1
    assert verdict.counts == {name: int(name in ("REGRESSION", "NO_CHANGE")) for name in LABELS}
    assert verdict.has_regression is True
