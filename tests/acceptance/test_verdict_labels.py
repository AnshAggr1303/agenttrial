"""Acceptance tests for spec 006, rules 1 to 7: `decide` gives each test its label, the two
intervals, `runs_needed` and a one-line `reason`.

`decide` is imported inside a helper: until it exists, each test fails by itself. The
statistics behind it are tested in test_verdict_stats.py, and the numbers next to the
label, the input and the suite in test_verdict_numbers.py.

Of a `reason`, only what the spec promises is tested: the counts as "11/20", and the
interval that decided in the form of rule 7, "95% CI -61 to -13", in points.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest

from agenttrial import Conversation, RunResults, ScoreReport

if TYPE_CHECKING:
    from agenttrial import SuiteVerdict, TestVerdict

Counts = tuple[int, int, int, int]  # old passes, old valid runs, new passes, new valid runs
Errors = tuple[int, int]  # errored runs of old and new

R, B, N, M, X = "REGRESSION", "IMPROVEMENT", "NO_CHANGE", "RUN_MORE", "INSUFFICIENT_DATA"
NOTHING: Counts = (0, 0, 0, 0)


def make_input(
    tests: dict[str, tuple[Counts, Errors]], versions: tuple[str, str] = ("v1", "v2")
) -> tuple[RunResults, ScoreReport]:
    """Results and their scores with these counts for each test."""
    results: dict[str, Any] = {}
    scores: dict[str, Any] = {}
    for test_id, (counts, errors) in tests.items():
        results[test_id] = {"test_id": test_id}
        scores[test_id] = {"test_id": test_id}
        sides = zip(("old", "new"), versions, (counts[:2], counts[2:]), errors, strict=True)
        for side, version, (passes, valid), errored in sides:
            statuses = ["error"] * errored + ["fail"] * (valid - passes) + ["pass"] * passes
            keys = [
                {"test_id": test_id, "run_index": index, "status": status}
                for index, status in enumerate(statuses)
            ]
            results[test_id][side] = [make_run(version, **key) for key in keys]
            scores[test_id][side] = [
                {**key, "version": version, "checks": [], "error": error_of(key["status"])}
                for key in keys
            ]
    now = datetime.now(UTC)
    return (
        RunResults.model_validate(
            {
                "run_id": "r",
                "started_at": now,
                "finished_at": now,
                "old_version": versions[0],
                "new_version": versions[1],
                "tests": results,
                "total_cost_usd": 0,
                "stopped_reason": None,
            }
        ),
        ScoreReport.model_validate({"tests": scores, "judge_calls": 0, "judge_cache_hits": 0}),
    )


def error_of(status: str) -> str | None:
    return "BotError: boom" if status == "error" else None


def make_run(version: str, *, test_id: str, run_index: int, status: str) -> Conversation:
    return Conversation.model_validate(
        {
            "id": f"{test_id}-{run_index}",
            "agent_version": version,
            "test_id": test_id,
            "run_index": run_index,
            "turns": [{"role": "user", "text": "help me"}],
            "outcome": {
                "ended_by": "error" if status == "error" else "agent",
                "error": error_of(status),
            },
        }
    )


def decide_suite(
    tests: dict[str, tuple[Counts, Errors]],
    versions: tuple[str, str] = ("v1", "v2"),
    **options: Any,
) -> SuiteVerdict:
    from agenttrial import decide

    return decide(*make_input(tests, versions), **options)


def decide_one(
    counts: Counts, *, m: int = 1, errors: Errors = (0, 0), **options: Any
) -> TestVerdict:
    """The verdict on one of `m` tests. The others have no runs at all, but count."""
    tests = {"t": (counts, errors)} | {f"empty-{i}": (NOTHING, (0, 0)) for i in range(1, m)}
    verdict = decide_suite(tests, **options)
    assert len(verdict.tests) == m
    return verdict.tests["t"]


def interval_in(reason: str) -> tuple[str, float, float]:
    """The confidence level as written, and the bounds in points."""
    number = r"([+-]?\d+(?:\.\d+)?)"
    text = reason.replace("\N{MINUS SIGN}", "-")
    found = re.findall(rf"(\d+(?:\.\d+)?)% CI {number}%? to {number}", text)
    assert len(found) == 1, reason
    [(level, low, high)] = found
    return level, float(low), float(high)


def check_reason(t: TestVerdict, counts: Counts, *, level: float, bounds: Iterable[float]) -> None:
    """One line, with both counts and this interval, rounded to a point or better."""
    assert len(t.reason.splitlines()) == 1
    assert t.reason == t.reason.strip()
    assert re.search(rf"(?<!\d){counts[0]}/{counts[1]}(?!\d)", t.reason), t.reason
    assert re.search(rf"(?<!\d){counts[2]}/{counts[3]}(?!\d)", t.reason), t.reason
    shown_level, shown_low, shown_high = interval_in(t.reason)
    assert float(shown_level) == pytest.approx(100 * level, abs=0.1), t.reason
    assert float(shown_level) < 100, t.reason
    low, high = bounds
    assert shown_low == pytest.approx(100 * low, abs=1), t.reason
    assert shown_high == pytest.approx(100 * high, abs=1), t.reason
    # Rounding must not move 0 into or out of the interval.
    assert (shown_low > 0) == (low > 0), t.reason
    assert (shown_high < 0) == (high < 0), t.reason


# Rule 1: too little data


@pytest.mark.parametrize(
    ("counts", "errors", "lacking", "enough"),
    [
        ((4, 4, 20, 20), (7, 0), ("old", "v1"), ("new", "v2")),
        ((20, 20, 0, 4), (0, 7), ("new", "v2"), ("old", "v1")),
        ((0, 0, 20, 20), (7, 0), ("old", "v1"), ("new", "v2")),
        ((5, 5, 0, 0), (0, 7), ("new", "v2"), ("old", "v1")),
    ],
    ids=["old", "new", "old, all errors", "new, all errors"],
)
def test_rule01_one_version_has_too_little(
    counts: Counts, errors: Errors, lacking: tuple[str, str], enough: tuple[str, str]
):
    t = decide_one(counts, errors=errors)
    assert t.label == X
    assert t.runs_needed is None
    assert len(t.reason.splitlines()) == 1
    # It names the version that lacks data (as old or new, or by its name) and its errors.
    assert re.search(rf"\b({'|'.join(lacking)})\b", t.reason, re.IGNORECASE), t.reason
    assert not re.search(rf"\b({'|'.join(enough)})\b", t.reason, re.IGNORECASE), t.reason
    assert re.search(r"\b7\b", t.reason), t.reason


def test_rule01_both_versions_have_too_little():
    t = decide_one((3, 3, 2, 2), errors=(17, 18))
    assert t.label == X
    assert re.search(r"\b(old|v1)\b", t.reason, re.IGNORECASE), t.reason
    assert re.search(r"\b(new|v2)\b", t.reason, re.IGNORECASE), t.reason
    assert re.search(r"\b17\b", t.reason), t.reason
    assert re.search(r"\b18\b", t.reason), t.reason


def test_rule01_no_runs_at_all():
    t = decide_one(NOTHING)
    assert t.label == X
    assert t.reason
    assert (t.diff, t.ci_low, t.ci_high, t.runs_needed) == (None, None, None, None)
    assert (t.adjusted_ci_low, t.adjusted_ci_high) == (None, None)


def test_rule01_the_reason_stays_on_one_line_for_any_version_name():
    tests = {"t": ((1, 1, 1, 1), (3, 3))}
    t = decide_suite(tests, versions=("v1\nold prompt", "v2\r\nnew\u2028prompt")).tests["t"]
    assert t.label == X
    assert len(t.reason.splitlines()) == 1


def test_rule01_exactly_the_minimum_is_enough():
    assert decide_one((5, 5, 0, 5)).label == R
    assert decide_one((4, 4, 0, 5)).label == X
    assert decide_one((5, 5, 0, 4)).label == X
    assert decide_one((5, 5, 0, 5), min_valid_runs=6).label == X
    assert decide_one((4, 4, 0, 4), min_valid_runs=4).label == R
    assert decide_one((1, 1, 0, 1), min_valid_runs=1).label == M


def test_rule01_errors_are_not_valid_runs():
    # 4 valid runs and 16 errors are 20 runs, but too little data.
    assert decide_one((4, 4, 20, 20), errors=(16, 0)).label == X


def test_rule01_what_can_be_computed_still_is():
    t = decide_one((4, 4, 0, 4))
    assert t.label == X
    assert t.diff == -1
    # wilson(0/4) is 0 to 0.489891, so the upper bound is -1 + sqrt(2) * 0.489891.
    assert (t.ci_low, t.ci_high) == pytest.approx((-1, -0.307190), abs=1e-5)


# Rules 2 to 5


@pytest.mark.parametrize(
    ("counts", "label", "bounds"),
    [
        ((19, 20, 11, 20), R, (-0.611942, -0.132731)),
        ((11, 20, 19, 20), B, (0.132731, 0.611942)),
        ((20, 20, 20, 20), N, (-0.161125, 0.161125)),
        ((0, 20, 0, 20), N, (-0.161125, 0.161125)),
        ((15, 20, 13, 20), M, (-0.357361, 0.176272)),
        ((5, 5, 5, 5), M, (-0.434482, 0.434482)),
        ((18, 20, 3, 6), R, (-0.720604, -0.028519)),
        ((3, 6, 18, 20), B, (0.028519, 0.720604)),
        # Bounds that would round to 0.
        ((46, 60, 36, 60), R, (-0.321171, -0.000192)),
        ((36, 60, 46, 60), B, (0.000192, 0.321171)),
        ((20, 20, 16, 20), M, (-0.416017, 0.000509)),
    ],
    ids=str,
)
def test_rules02_to_05_one_test(counts: Counts, label: str, bounds: tuple[float, float]):
    t = decide_one(counts, errors=(2, 1))
    assert t.label == label
    assert t.test_id == "t"
    assert t.diff == pytest.approx(counts[2] / counts[3] - counts[0] / counts[1], abs=1e-12)
    assert (t.ci_low, t.ci_high) == pytest.approx(bounds, abs=1e-6)
    # With one test there is nothing to correct for.
    assert (t.adjusted_ci_low, t.adjusted_ci_high) == (t.ci_low, t.ci_high)
    assert (t.runs_needed is not None) == (label == M)
    check_reason(t, counts, level=0.95, bounds=bounds)
    assert interval_in(t.reason)[0] == "95"


def test_errors_never_change_the_label_or_the_interval():
    clean = decide_one((19, 20, 18, 20))
    for errors in [(0, 20), (20, 0), (3, 30)]:
        t = decide_one((19, 20, 18, 20), errors=errors)
        assert (t.label, t.diff, t.ci_low, t.ci_high) == (
            clean.label,
            clean.diff,
            clean.ci_low,
            clean.ci_high,
        )


def test_rule04_the_margin():
    low = -0.357361
    assert decide_one((15, 20, 13, 20), margin=-low - 0.001).label == M
    assert decide_one((15, 20, 13, 20), margin=-low + 0.001).label == N
    assert decide_one((5, 5, 5, 5), margin=1).label == N  # 1 is still allowed
    # A bound exactly at the margin is NO_CHANGE.
    t = decide_one((15, 20, 13, 20))
    assert t.ci_low is not None
    assert decide_one((15, 20, 13, 20), margin=-t.ci_low).label == N


@pytest.mark.parametrize(
    ("counts", "confidence", "label", "bounds"),
    [
        ((20, 20, 16, 20), 0.90, R, (-0.378377, -0.039930)),
        ((20, 20, 15, 20), 0.99, M, (-0.537189, 0.047496)),
        ((19, 20, 11, 20), 0.99, R, (-0.664768, -0.042573)),
    ],
    ids=str,
)
def test_the_confidence_setting(
    counts: Counts, confidence: float, label: str, bounds: tuple[float, float]
):
    t = decide_one(counts, confidence=confidence)
    assert t.label == label
    assert (t.ci_low, t.ci_high) == pytest.approx(bounds, abs=1e-6)
    check_reason(t, counts, level=confidence, bounds=bounds)


# Rule 6: many tests

EXAMPLE: Counts = (19, 20, 11, 20)
EXAMPLE_95 = (-0.611942, -0.132731)


@pytest.mark.parametrize(
    ("m", "label", "adjusted"),
    [
        (3, R, (-0.649984, -0.068942)),
        (10, R, (-0.682573, -0.009615)),
        (50, M, (-0.716294, 0.056444)),
    ],
)
def test_rule06_the_correction_for_m_tests(m: int, label: str, adjusted: tuple[float, float]):
    # The other tests have no runs, and count all the same.
    t = decide_one(EXAMPLE, m=m)
    assert t.label == label
    assert (t.ci_low, t.ci_high) == pytest.approx(EXAMPLE_95, abs=1e-6)
    assert (t.adjusted_ci_low, t.adjusted_ci_high) == pytest.approx(adjusted, abs=1e-6)
    if label == R:  # decided by the corrected interval
        check_reason(t, EXAMPLE, level=1 - 0.05 / m, bounds=adjusted)
    else:  # decided by rule 5, without the correction
        check_reason(t, EXAMPLE, level=0.95, bounds=EXAMPLE_95)


def test_rule06_improvements_are_corrected_too():
    counts = (11, 20, 19, 20)
    t = decide_one(counts, m=3)
    assert t.label == B
    check_reason(t, counts, level=1 - 0.05 / 3, bounds=(0.068942, 0.649984))
    # Not significant with 50 tests. A drop is ruled out, so this is NO_CHANGE.
    t = decide_one(counts, m=50)
    assert t.label == N
    check_reason(t, counts, level=0.95, bounds=(0.132731, 0.611942))


@pytest.mark.parametrize("m", [1, 3, 50])
def test_rule06_no_correction(m: int):
    t = decide_one(EXAMPLE, m=m, correction="none")
    assert t.label == R
    assert (t.ci_low, t.ci_high) == pytest.approx(EXAMPLE_95, abs=1e-6)
    assert (t.adjusted_ci_low, t.adjusted_ci_high) == (t.ci_low, t.ci_high)
    check_reason(t, EXAMPLE, level=0.95, bounds=EXAMPLE_95)


def test_rule06_the_correction_uses_the_confidence_setting():
    # 1 - 0.10 / 2 = 0.95
    t = decide_one(EXAMPLE, m=2, confidence=0.90)
    assert (t.ci_low, t.ci_high) == pytest.approx((-0.581969, -0.179018), abs=1e-6)
    assert (t.adjusted_ci_low, t.adjusted_ci_high) == pytest.approx(EXAMPLE_95, abs=1e-6)
    check_reason(t, EXAMPLE, level=0.95, bounds=EXAMPLE_95)


def test_rule06_no_change_and_run_more_are_not_corrected():
    # With 50 tests the corrected interval is -0.35 to 0.35: beyond the margin.
    t = decide_one((20, 20, 20, 20), m=50)
    assert t.label == N
    assert t.adjusted_ci_low == pytest.approx(-0.351230, abs=1e-6)
    check_reason(t, (20, 20, 20, 20), level=0.95, bounds=(-0.161125, 0.161125))


UNCONFIRMED = r"\bnot( yet)? confirmed\b|n't( yet)? confirmed\b|\bunconfirmed\b"


@pytest.mark.parametrize(
    ("counts", "m", "uncorrected", "label"),
    [
        (EXAMPLE, 50, R, M),
        ((20, 20, 15, 20), 3, R, M),
        ((60, 60, 55, 60), 3, R, N),
        # Improvements. Their lower bound is above 0, so rule 4 always makes them NO_CHANGE.
        ((11, 20, 19, 20), 50, B, N),  # 0.1327 alone, -0.0564 corrected
        ((15, 20, 20, 20), 3, B, N),  # 0.0378 alone, -0.0220 corrected
        ((55, 60, 60, 60), 3, B, N),  # 0.0068 alone, -0.0187 corrected
    ],
    ids=str,
)
def test_a_difference_that_the_correction_takes_away_is_mentioned(
    counts: Counts, m: int, uncorrected: str, label: str
):
    alone = decide_one(counts)
    assert alone.label == uncorrected
    assert not re.search(UNCONFIRMED, alone.reason, re.IGNORECASE)
    t = decide_one(counts, m=m)
    assert t.label == label
    assert re.search(UNCONFIRMED, t.reason, re.IGNORECASE), t.reason
    assert re.search(rf"(?<![\d.]){m}(?![\d.]*\d)(?!%)", t.reason), t.reason
    assert t.ci_low is not None
    assert t.ci_high is not None
    check_reason(t, counts, level=0.95, bounds=(t.ci_low, t.ci_high))


@pytest.mark.parametrize(
    "counts", [(15, 20, 13, 20), (13, 20, 15, 20), (20, 20, 20, 20), (0, 20, 20, 20)], ids=str
)
def test_other_reasons_do_not_mention_an_unconfirmed_difference(counts: Counts):
    assert not re.search(UNCONFIRMED, decide_one(counts, m=50).reason, re.IGNORECASE)


def test_reason_with_a_corrected_bound_close_to_0():
    # The corrected upper bound is -0.0022: a fifth of a point.
    counts = (20, 20, 11, 20)
    t = decide_one(counts, m=50)
    assert t.label == R
    check_reason(t, counts, level=0.999, bounds=(-0.762922, -0.002189))


def test_reason_with_a_level_close_to_100():
    # 99.995%, which must not be shown as 100%.
    counts = (20, 20, 0, 20)
    t = decide_one(counts, m=1000)
    assert t.label == R
    check_reason(t, counts, level=0.99995, bounds=(-1, -0.361801))


def test_decide_and_classify_agree():
    from agenttrial.verdict.stats import classify

    grid: list[Counts] = [
        (old, old_n, new, new_n)
        for old_n, new_n in [(5, 5), (6, 4), (5, 7)]
        for old in range(old_n + 1)
        for new in range(new_n + 1)
    ] + [
        (old, 14, new, new_n)
        for new_n in (12, 14)
        for old in (0, 7, 11, 14)
        for new in (0, 3, 6, 9, 12)
    ]
    tests = {str(i): (counts, (i % 3, 0)) for i, counts in enumerate(grid)}
    for correction, m in [("none", 1), ("bonferroni", len(grid))]:
        verdict = decide_suite(tests, correction=correction)
        found = {counts: verdict.tests[str(i)].label for i, counts in enumerate(grid)}
        assert found == {counts: classify(*counts, tests=m) for counts in grid}
        assert set(found.values()) == {R, B, N, M, X}


# Rule 5: runs_needed. Expected are z^2 * (v_old + v_new) / w^2, rounded up.


@pytest.mark.parametrize(
    ("counts", "options", "expected"),
    [
        # |d| < margin: w = margin - |d|, and z at the confidence without the correction.
        ((15, 20, 13, 20), {}, 160),  # 159.42
        ((15, 20, 13, 20), {"m": 50}, 160),
        ((15, 20, 13, 20), {"confidence": 0.90}, 113),  # 112.28
        ((15, 20, 13, 20), {"margin": 0.30}, 40),  # 39.86
        ((15, 20, 12, 20), {}, 657),  # 656.89
        ((3, 10, 2, 12), {}, 302),  # 301.55
        # A pass rate of 0 or 1 counts as 0.05 or 0.95.
        ((5, 5, 5, 5), {}, 10),  # 9.12
        ((0, 5, 0, 5), {}, 10),
        # |d| >= margin: w = |d|, and z with the correction.
        ((19, 20, 13, 20), {"m": 50}, 34),  # 33.08
        ((20, 20, 16, 20), {"m": 3}, 30),  # 29.73
        ((3, 5, 2, 5), {}, 47),  # 46.10
        # |d| is exactly the margin, but 0.95 - 0.75 is 0.19999999999999996 in floats.
        ((19, 20, 15, 20), {}, 23),  # 22.57
        ((12, 20, 9, 20), {"margin": 0.15}, 84),  # 83.23
        # A gain counts by its size too, here one of exactly the margin.
        ((5, 10, 7, 10), {}, 45),  # 44.18
        ((5, 10, 7, 10), {"m": 3}, 66),  # 65.91
        # Always more than there already are.
        ((20, 20, 16, 20), {}, 21),  # 19.93
        ((19, 20, 11, 20), {"m": 50}, 21),  # 19.96
        ((5, 5, 1, 5), {"m": 50}, 6),  # 3.51
        ((10, 10, 10, 10), {"m": 3}, 11),  # 9.12
        ((30, 30, 5, 5), {}, 31),  # 9.12, but the old version has 30
        # At most 1000.
        ((12, 20, 9, 20), {"margin": 0.16}, 1000),  # 18727.11
        ((5, 5, 5, 5), {"margin": 1e-9}, 1000),
        ((5, 5, 5, 5), {"margin": 5e-324}, 1000),  # its square is 0 in floats
    ],
    ids=str,
)
def test_rule05_runs_needed(counts: Counts, options: dict[str, Any], expected: int):
    t = decide_one(counts, **options)
    assert t.label == M
    assert type(t.runs_needed) is int
    assert t.runs_needed == expected


def test_rule05_runs_needed_ignores_errors():
    assert decide_one((5, 5, 5, 5), errors=(30, 0)).runs_needed == 10


def test_rule05_1000_stays_the_cap_even_with_1000_runs():
    t = decide_one((500, 1000, 500, 1000), margin=0.01)
    assert t.label == M
    assert t.runs_needed == 1000


@pytest.mark.parametrize("counts", [(19, 20, 11, 20), (11, 20, 19, 20), (20, 20, 20, 20)], ids=str)
def test_rule05_only_run_more_has_runs_needed(counts: Counts):
    assert decide_one(counts).runs_needed is None
