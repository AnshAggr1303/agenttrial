"""From scored runs to one verdict per test (spec 006). Pure: no I/O, clock or randomness."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from functools import partial

from agenttrial.evals import RunScore, ScoreReport
from agenttrial.format import Conversation
from agenttrial.runner import RunResults
from agenttrial.verdict.models import (
    Correction,
    Label,
    SuiteVerdict,
    TestVerdict,
    VersionStats,
    summarize,
)
from agenttrial.verdict.stats import (
    MAX_RUNS,
    classify,
    corrected_confidence,
    newcombe,
    pass_at_k,
    reaches_margin,
    runs_needed,
)

# A run and its score, matched by run number.
Scored = list[tuple[Conversation, RunScore]]


def decide(
    results: RunResults,
    scores: ScoreReport,
    *,
    confidence: float = 0.95,
    margin: float = 0.20,
    min_valid_runs: int = 5,
    k: int = 5,
    correction: Correction = "bonferroni",
) -> SuiteVerdict:
    """Say for every test whether the new version is worse, better, the same, or unclear.

    `scores` must be the scores of exactly these `results`. `margin` is the smallest drop
    in pass rate that matters, and `correction` keeps a suite of many tests from raising
    false alarms by chance. Raises ValueError for bad settings or scores that don't match.
    """
    _check_settings(confidence, margin, min_valid_runs, k, correction)
    matched = _match(results, scores)
    # Every test counts, also one with too little data.
    m = len(matched) if correction == "bonferroni" else 1
    tests = {
        test_id: _judge_test(
            test_id,
            _stats(old, k),
            _stats(new, k),
            confidence=confidence,
            margin=margin,
            min_valid_runs=min_valid_runs,
            m=m,
        )
        for test_id, (old, new) in matched.items()
    }
    return SuiteVerdict(
        tests=tests,
        confidence=confidence,
        margin=margin,
        min_valid_runs=min_valid_runs,
        k=k,
        correction=correction,
        **summarize(tests),
    )


def _check_settings(
    confidence: object, margin: object, min_valid_runs: object, k: object, correction: object
) -> None:
    def number(value: object) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    # The comparisons are written so that NaN fails them.
    if not (number(confidence) and 0 < confidence < 1):  # type: ignore[operator]
        raise ValueError("confidence must be a number between 0 and 1, both excluded")
    if not (number(margin) and 0 < margin <= 1):  # type: ignore[operator]
        raise ValueError("margin must be a number above 0 and at most 1")
    for name, value in (("min_valid_runs", min_valid_runs), ("k", k)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be an int of at least 1")
    if correction not in ("bonferroni", "none"):
        raise ValueError("correction must be 'bonferroni' or 'none'")


def _match(results: RunResults, scores: ScoreReport) -> dict[str, tuple[Scored, Scored]]:
    """Pair every run with its score by run number, never by position."""
    unmatched = sorted(results.tests.keys() ^ scores.tests.keys())
    if unmatched:
        names = ", ".join(map(repr, unmatched))
        raise ValueError(f"results and scores are for different tests: {names}")

    def pair(test_id: str, runs: list[Conversation], given: list[RunScore]) -> Scored:
        # score_results numbers a run without a run_index 0.
        by_number = {run.run_index or 0: run for run in runs}
        scored = {score.run_index: score for score in given}
        if (
            len(by_number) != len(runs)
            or len(scored) != len(given)
            or by_number.keys() != scored.keys()
            or any(
                score.test_id != test_id or score.version != by_number[number].agent_version
                for number, score in scored.items()
            )
        ):
            raise ValueError(f"the scores of test {test_id!r} are not those of its results")
        return [(run, scored[number]) for number, run in by_number.items()]

    return {
        test_id: (
            pair(test_id, runs.old, scores.tests[test_id].old),
            pair(test_id, runs.new, scores.tests[test_id].new),
        )
        for test_id, runs in results.tests.items()
    }


def _mean(values: Sequence[float | None]) -> float | None:
    reported = [value for value in values if value is not None]
    return math.fsum(reported) / len(reported) if reported else None


def _latency(run: Conversation) -> int | None:
    reported = [turn.latency_ms for turn in run.turns if turn.latency_ms is not None]
    return sum(reported) if reported else None


def _stats(side: Scored, k: int) -> VersionStats:
    valid = [run for run, score in side if score.status != "error"]
    passes = sum(score.status == "pass" for _, score in side)
    errors = len(side) - len(valid)
    return VersionStats(
        passes=passes,
        valid_runs=len(valid),
        errors=errors,
        # By what happened, never by the error text: that is free-form.
        unjudged=sum(score.status == "error" and not run.errored for run, score in side),
        pass_rate=passes / len(valid) if valid else None,
        pass_at_k=pass_at_k(passes, len(valid), k),
        error_rate=errors / len(side) if side else None,
        mean_cost_usd=_mean([run.cost_usd for run in valid]),
        mean_latency_ms=_mean([_latency(run) for run in valid]),
        mean_tool_calls=_mean([len(run.tool_path) for run in valid]),
    )


def _change(old: float | None, new: float | None) -> float | None:
    if old is None or new is None or old == 0:
        return None
    return (new - old) / old


def _error_warning(old: VersionStats, new: VersionStats) -> bool:
    old_runs, new_runs = old.valid_runs + old.errors, new.valid_runs + new.errors
    if not old_runs or not new_runs:
        return False
    # Exact: 0.3 - 0.1 is below 0.2 in floats.
    return Fraction(new.errors, new_runs) - Fraction(old.errors, old_runs) >= Fraction(1, 5)


def _judge_test(
    test_id: str,
    old: VersionStats,
    new: VersionStats,
    *,
    confidence: float,
    margin: float,
    min_valid_runs: int,
    m: int,
) -> TestVerdict:
    counts = (old.passes, old.valid_runs, new.passes, new.valid_runs)
    rules = partial(
        classify,
        *counts,
        confidence=confidence,
        margin=margin,
        min_valid_runs=min_valid_runs,
        tests=m,
    )
    label = rules(old_unjudged=old.unjudged, new_unjudged=new.unjudged)
    # What the valid runs alone say. If that isn't the label, the safeguard withheld it.
    alone = rules()
    withheld = alone if alone != label else None
    diff = ci = adjusted = needed = None
    if old.pass_rate is not None and new.pass_rate is not None:
        diff = float(Fraction(new.passes, new.valid_runs) - Fraction(old.passes, old.valid_runs))
        ci = newcombe(*counts, confidence)
        adjusted = newcombe(*counts, corrected_confidence(confidence, m))
    # More runs don't settle a withheld label; scoring again does.
    if label == "RUN_MORE" and withheld is None:
        needed = runs_needed(*counts, confidence=confidence, margin=margin, tests=m)

    if label == "INSUFFICIENT_DATA":
        reason = _too_little_data(old, new, min_valid_runs)
    elif withheld is not None:
        reason = _withheld(withheld, old, new)
    else:
        assert diff is not None and ci is not None and adjusted is not None
        start = _passed(old, new)
        reason = _reason(start, label, counts, diff, ci, adjusted, needed, confidence, margin, m)

    return TestVerdict(
        test_id=test_id,
        label=label,
        reason=reason,
        old=old,
        new=new,
        diff=diff,
        ci_low=ci[0] if ci else None,
        ci_high=ci[1] if ci else None,
        adjusted_ci_low=adjusted[0] if adjusted else None,
        adjusted_ci_high=adjusted[1] if adjusted else None,
        runs_needed=needed,
        cost_change=_change(old.mean_cost_usd, new.mean_cost_usd),
        latency_change=_change(old.mean_latency_ms, new.mean_latency_ms),
        tool_calls_change=_change(old.mean_tool_calls, new.mean_tool_calls),
        error_warning=_error_warning(old, new),
    )


# The reasons. They are read by people who aren't statisticians.


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _too_little_data(old: VersionStats, new: VersionStats, min_valid_runs: int) -> str:
    lacking = [
        f"the {name} version has {_count(side.valid_runs, 'valid run')} ({side.errors} errored)"
        for name, side in (("old", old), ("new", new))
        if side.valid_runs < min_valid_runs
    ]
    return f"not enough data: {' and '.join(lacking)}; at least {min_valid_runs} are needed"


def _passed(old: VersionStats, new: VersionStats) -> str:
    return f"new passes {new.passes}/{new.valid_runs} vs {old.passes}/{old.valid_runs}"


def _withheld(label: Label, old: VersionStats, new: VersionStats) -> str:
    sides = [(name, side.unjudged) for name, side in (("old", old), ("new", new))]
    runs = " and ".join(_count(number, f"{name} run") for name, number in sides if number)
    one = old.unjudged + new.unjudged == 1
    verb, cause = ("wasn't", "judge error") if one else ("weren't", "judge errors")
    return f"{_passed(old, new)}; would be {label}, but {runs} {verb} judged ({cause}); score again"


def _points(rate: float, *, unlike: float = 0.0) -> str:
    """A rate in points, with enough decimals not to look like 0 or `unlike` if it isn't."""
    value = rate * 100
    for places in range(13):
        text = f"{value:.{places}f}"
        if all(value == other or float(text) != other for other in (0.0, unlike * 100)):
            return "0" if float(text) == 0 else text
    return f"{value:.17g}"


def _level(confidence: float) -> str:
    """A confidence in percent that doesn't round to 0 or 100."""
    value = confidence * 100
    for places in range(1, 17):
        text = f"{value:.{places}f}"
        if 0 < float(text) < 100:
            return text.rstrip("0").rstrip(".")
    return f"{value:.17g}"


def _interval(ci: tuple[float, float], confidence: float, margin: float) -> str:
    # A bound beyond the margin must not be rounded onto it either.
    low, high = (_points(bound, unlike=-margin) for bound in ci)
    low, high = (f"+{x}" if bound > 0 else x for x, bound in zip((low, high), ci, strict=True))
    return f"{_level(confidence)}% CI {low} to {high}"


def _reason(
    start: str,
    label: Label,
    counts: tuple[int, int, int, int],
    diff: float,
    ci: tuple[float, float],
    adjusted: tuple[float, float],
    needed: int | None,
    confidence: float,
    margin: float,
    m: int,
) -> str:
    _, old_n, _, new_n = counts
    size = _points(abs(diff))
    change = f"{'drop' if diff < 0 else 'rise'} of {size} {'point' if size == '1' else 'points'}"
    if diff == 0:
        change = "same pass rate"
    allowed = f"the margin of {margin * 100:g} points"

    if label in ("REGRESSION", "IMPROVEMENT"):
        stricter = f", stricter because there are {m} tests" if m > 1 else ""
        interval = _interval(adjusted, corrected_confidence(confidence, m), margin)
        return f"{start}; {change} is beyond noise ({interval}{stricter})"

    interval = f"({_interval(ci, confidence, margin)})"
    # Real for this test alone, but not after the correction.
    unconfirmed = ci[1] < 0 or ci[0] > 0
    if unconfirmed:
        change = (
            f"{change} is beyond noise for this test alone, "
            f"but not confirmed once all {m} tests are accounted for"
        )

    if label == "NO_CHANGE":
        safe = f"any drop is within {allowed}"
        if unconfirmed and diff > 0:
            safe = f"a drop beyond {allowed} is ruled out"
        return f"{start}; {change}; {safe} {interval}"

    assert needed is not None
    if needed < MAX_RUNS:
        advice = f"about {needed} runs per version may settle it"
    elif max(old_n, new_n) < MAX_RUNS:
        advice = f"even {MAX_RUNS} runs per version may not settle it"
    else:
        advice = "even many more runs may not settle it"
    if unconfirmed:
        finding = change
    elif diff == 0:
        finding = f"{change}, but a drop beyond {allowed} is not ruled out"
    elif diff > 0:
        finding = f"{change} could be noise, and a drop beyond {allowed} is not ruled out"
    elif reaches_margin(*counts, margin):
        finding = f"{change} could still be noise"
    else:
        finding = f"{change} could be noise, but a drop beyond {allowed} is not ruled out"
    return f"{start}; {finding} {interval}; {advice}"
