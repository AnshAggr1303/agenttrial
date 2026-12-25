"""The statistics of the verdict (spec 006), as pure functions on pass counts.

`d` is always the new pass rate minus the old one, so a drop is negative.
"""

from __future__ import annotations

import math
from fractions import Fraction
from statistics import NormalDist

from agenttrial.verdict.models import Label

MAX_RUNS = 1000  # the most `runs_needed` ever asks for


def _z(confidence: float) -> float:
    # From the lower tail: 1 - (1 - confidence) / 2 would round to 1 near a confidence of 1.
    return -NormalDist().inv_cdf((1 - confidence) / 2)


def corrected_confidence(confidence: float, tests: int) -> float:
    """The level for one of `tests` tests after Bonferroni: 1 - (1 - confidence) / tests."""
    if tests <= 1:
        return confidence  # exactly: 1 - (1 - c) is not always c in floats
    # Never 1, which would have no z.
    return min(1 - (1 - confidence) / tests, math.nextafter(1, 0))


def wilson(passes: int, n: int, confidence: float) -> tuple[float, float]:
    """The score interval of a pass rate, without continuity correction.

    E. B. Wilson, "Probable inference, the law of succession, and statistical
    inference", Journal of the American Statistical Association 22 (1927), 209-212.
    """
    z = _z(confidence)
    p = passes / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    # The limits at the ends are exact; float noise must not move them.
    low = 0.0 if passes == 0 else max(0.0, centre - half)
    high = 1.0 if passes == n else min(1.0, centre + half)
    return low, high


def newcombe(
    old_passes: int, old_n: int, new_passes: int, new_n: int, confidence: float
) -> tuple[float, float]:
    """The interval of d, built from the two Wilson intervals.

    R. G. Newcombe, "Interval estimation for the difference between independent
    proportions: comparison of eleven methods", Statistics in Medicine 17 (1998),
    873-890, method 10.
    """
    old, new = old_passes / old_n, new_passes / new_n
    old_low, old_high = wilson(old_passes, old_n, confidence)
    new_low, new_high = wilson(new_passes, new_n, confidence)
    d = float(_difference(old_passes, old_n, new_passes, new_n))
    low = d - math.hypot(new - new_low, old_high - old)
    high = d + math.hypot(new_high - new, old - old_low)
    return max(-1.0, low), min(1.0, high)


def pass_at_k(passes: int, n: int, k: int) -> float | None:
    """The chance that k runs in a row all pass: C(passes, k) / C(n, k), k capped at n.

    Unbiased, unlike (passes / n) ** k. None without runs.
    """
    if n == 0:
        return None
    k = min(k, n)
    # Dividing the exact ints: the binomials alone can be too big for a float.
    return math.comb(passes, k) / math.comb(n, k)


def _difference(old_passes: int, old_n: int, new_passes: int, new_n: int) -> Fraction:
    return Fraction(new_passes, new_n) - Fraction(old_passes, old_n)


def _as_written(value: float) -> Fraction:
    # The margin the user typed, 1/5 for 0.2, not the float closest to it.
    return Fraction(repr(float(value)))


def reaches_margin(old_passes: int, old_n: int, new_passes: int, new_n: int, margin: float) -> bool:
    """Whether the size of d is at least the margin, compared exactly."""
    return abs(_difference(old_passes, old_n, new_passes, new_n)) >= _as_written(margin)


def runs_needed(
    old_passes: int,
    old_n: int,
    new_passes: int,
    new_n: int,
    *,
    confidence: float,
    margin: float,
    tests: int = 1,
) -> int:
    """Roughly how many runs per version would settle a RUN_MORE, at most MAX_RUNS.

    Normal approximation: z^2 * (v_old + v_new) / w^2 with v = p * (1 - p).
    """
    d = abs(_difference(old_passes, old_n, new_passes, new_n))
    if reaches_margin(old_passes, old_n, new_passes, new_n, margin):
        # The drop can't be ruled out, so more runs can only show a difference.
        width, z = d, _z(corrected_confidence(confidence, tests))
    else:
        width, z = _as_written(margin) - d, _z(confidence)

    variance = 0.0
    for passes, n in ((old_passes, old_n), (new_passes, new_n)):
        # A rate of 0 or 1 would claim that there is no noise at all.
        p = min(max(passes / n, 0.05), 0.95)
        variance += p * (1 - p)

    # Exact: a tiny width squared is 0 in floats.
    needed = Fraction(z * z * variance)
    square = width * width
    estimate = MAX_RUNS if needed >= MAX_RUNS * square else math.ceil(needed / square)
    # More than either version already has, or it would not be "more".
    return min(max(estimate, old_n + 1, new_n + 1), MAX_RUNS)


def _survives_outage(
    label: Label,
    counts: tuple[int, int, int, int],
    old_unjudged: int,
    new_unjudged: int,
    level: float,
) -> bool:
    """Whether a REGRESSION or IMPROVEMENT holds whatever the judge's outage hid.

    A failed check needs no judge, so an outage leaves mostly failures behind.
    """
    old_passes, old_n, new_passes, new_n = counts
    old_all, new_all = old_n + old_unjudged, new_n + new_unjudged
    low, high = newcombe(
        old_passes + old_unjudged, old_all, new_passes + new_unjudged, new_all, level
    )
    if label == "REGRESSION":
        return high < 0
    # Passes too: an outage of the old version's calls can't be undone by counting fails.
    return low > 0 and newcombe(old_passes, old_all, new_passes, new_all, level)[0] > 0


def classify(
    old_passes: int,
    old_n: int,
    new_passes: int,
    new_n: int,
    *,
    confidence: float = 0.95,
    margin: float = 0.20,
    min_valid_runs: int = 5,
    tests: int = 1,
    old_unjudged: int = 0,
    new_unjudged: int = 0,
) -> Label:
    """Rules 1 to 6 and 16 to 20 of spec 006. `old_n` and `new_n` count valid runs.

    `tests` is how many tests are corrected for (Bonferroni); 1 means none. The
    unjudged runs passed their checks, but the judge errored on them.
    """
    if min(old_n, new_n) < min_valid_runs:
        return "INSUFFICIENT_DATA"
    counts = (old_passes, old_n, new_passes, new_n)
    # Calling a change real is corrected for the number of tests...
    level = corrected_confidence(confidence, tests)
    low, high = newcombe(*counts, level)
    if high < 0 or low > 0:
        label: Label = "REGRESSION" if high < 0 else "IMPROVEMENT"
        held = _survives_outage(label, counts, old_unjudged, new_unjudged, level)
        # Never NO_CHANGE: there is something to see, once the runs are judged.
        return label if held else "RUN_MORE"
    # ...but calling a test safe is not: that would only get harder with more tests.
    low, _ = newcombe(*counts, confidence)
    return "NO_CHANGE" if low >= -margin else "RUN_MORE"
