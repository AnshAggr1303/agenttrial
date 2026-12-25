"""Acceptance tests for spec 006: the pure functions of `agenttrial.verdict.stats`.

Wilson and Newcombe intervals (definitions and rule 15), pass^k (rule 8) and the label
from counts (rules 1 to 6). The functions are imported inside helpers: until they exist,
each test fails by itself.

Numbers without a source were computed outside this project in 50-digit arithmetic, by
solving the score equation with bisection instead of using a closed formula.
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Any

import pytest

Interval = tuple[float, float]
Counts = tuple[int, int, int, int]  # old passes, old runs, new passes, new runs


def wilson(passes: int, n: int, confidence: float = 0.95) -> Interval:
    from agenttrial.verdict.stats import wilson

    return wilson(passes, n, confidence)


def newcombe(counts: Counts, confidence: float = 0.95) -> Interval:
    from agenttrial.verdict.stats import newcombe

    return newcombe(*counts, confidence)


def pass_at_k(passes: int, n: int, k: int) -> float | None:
    from agenttrial.verdict.stats import pass_at_k

    return pass_at_k(passes, n, k)


def classify(counts: Counts, **options: Any) -> str:
    from agenttrial.verdict.stats import classify

    return classify(*counts, **options)


def swap(counts: Counts) -> Counts:
    old_passes, old_n, new_passes, new_n = counts
    return new_passes, new_n, old_passes, old_n


# Unequal sizes, and every count of small ones, including 0/n and n/n.
GRID: list[Counts] = [
    (old, old_n, new, new_n)
    for old_n, new_n in [(1, 1), (5, 5), (5, 8), (9, 4)]
    for old in range(old_n + 1)
    for new in range(new_n + 1)
] + [
    (old, old_n, new, new_n)
    for old_n, new_n in [(20, 20), (20, 50), (100, 30)]
    for old in range(0, old_n + 1, old_n // 10)
    for new in range(0, new_n + 1, new_n // 10)
]


# Wilson


@pytest.mark.parametrize(
    ("passes", "n", "expected"),
    [
        # R. G. Newcombe, "Two-sided confidence intervals for the single proportion:
        # comparison of seven methods", Statistics in Medicine 17 (1998), 857-872, Table I,
        # method 3. The last three were checked against the tests of the R package ratesci
        # (tests/testthat/test3.R), which cite that paper; the first is from memory. All
        # four agree with our own computation. The paper itself was not at hand.
        (81, 263, (0.2553, 0.3662)),
        (15, 148, (0.0624, 0.1605)),
        (0, 20, (0.0000, 0.1611)),
        (1, 29, (0.0061, 0.1718)),
    ],
)
def test_wilson_published_examples(passes: int, n: int, expected: Interval):
    # 0.00006: the published numbers are rounded to 4 decimals.
    assert wilson(passes, n) == pytest.approx(expected, abs=0.00006)


@pytest.mark.parametrize(
    ("passes", "n", "confidence", "expected"),
    [
        (19, 20, 0.95, (0.763869, 0.991119)),
        (11, 20, 0.95, (0.342085, 0.741802)),
        (10, 10, 0.95, (0.722467, 1.0)),
        (0, 1, 0.95, (0.0, 0.793451)),
        (1, 1, 0.95, (0.206549, 1.0)),
        (500, 1000, 0.95, (0.469070, 0.530930)),
        (8, 10, 0.90, (0.540793, 0.931442)),
        (8, 10, 0.99, (0.400819, 0.959869)),
        (1, 2, 0.50, (0.284759, 0.715241)),
    ],
)
def test_wilson_computed_examples(passes: int, n: int, confidence: float, expected: Interval):
    assert wilson(passes, n, confidence) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("confidence", [0.5, 0.9, 0.95, 0.999])
@pytest.mark.parametrize("n", [1, 2, 5, 20, 148, 10_000])
def test_wilson_solves_the_score_equation(n: int, confidence: float):
    # What defines the interval: each limit L has (p - L)^2 = z^2 * L * (1 - L) / n.
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    for passes in sorted({0, 1, n // 3, n // 2, n - 1, n}):
        p = passes / n
        low, high = wilson(passes, n, confidence)
        assert 0 <= low <= p + 1e-12
        assert p - 1e-12 <= high <= 1
        assert low < high
        for limit in (low, high):
            assert (p - limit) ** 2 == pytest.approx(z**2 * limit * (1 - limit) / n, abs=1e-12)


@pytest.mark.parametrize("n", [1, 5, 38, 77, 1000])
def test_wilson_at_the_ends(n: int):
    # Never outside 0 to 1, not even by float noise, and never of width 0.
    low, high = wilson(0, n)
    assert low == pytest.approx(0, abs=1e-12)
    assert 0 <= low < high < 1
    low, high = wilson(n, n)
    assert high == pytest.approx(1, abs=1e-12)
    assert 0 < low < high <= 1


# Newcombe

# R. G. Newcombe, "Interval estimation for the difference between independent proportions:
# comparison of eleven methods", Statistics in Medicine 17 (1998), 873-890, Table II,
# method 10 ("score, no continuity correction"), 95%, for p1 - p2.
#
# What was checked against what (the paper itself was not at hand):
# - (a), (b) and (g) against W. Garner, "Constructing Confidence Intervals for the
#   Differences of Binomial Proportions in SAS", WUSS 2016, paper 127, Table 2, which
#   reprints these columns of Newcombe's Table II:
#   https://www.lexjansen.com/wuss/2016/127_Final_Paper_PDF.pdf
# - (d) against the tests of the R package ratesci, "Newcombe RD example (d)":
#   https://github.com/petelaud/ratesci/blob/master/tests/testthat/test3.R
# - (c), (e), (f) and (h) are Table II as remembered. No source was found to check them.
# - All eight agree to 4 decimals with our own computation (see the top of this file).
TABLE_II = {
    "a": ((56, 70), (48, 80), (0.0524, 0.3339)),
    "b": ((9, 10), (3, 10), (0.1705, 0.8090)),
    "c": ((6, 7), (2, 7), (0.0582, 0.8062)),
    "d": ((5, 56), (0, 29), (-0.0381, 0.1926)),
    "e": ((0, 10), (0, 20), (-0.1611, 0.2775)),
    "f": ((0, 10), (0, 10), (-0.2775, 0.2775)),
    "g": ((10, 10), (0, 20), (0.6791, 1.0000)),
    "h": ((10, 10), (0, 10), (0.6075, 1.0000)),
}


@pytest.mark.parametrize("name", TABLE_II)
def test_rule15_newcombe_table_ii(name: str):
    first, second, (low, high) = TABLE_II[name]
    # Ours is new minus old, so the paper's group 1 is the new version. 0.00006 allows for
    # the rounding to 4 decimals; (c) is 0.80625, a tie that can be rounded either way.
    assert newcombe((*second, *first)) == pytest.approx((low, high), abs=0.00006)
    # The other way round, the limits change sign and place.
    assert newcombe((*first, *second)) == pytest.approx((-high, -low), abs=0.00006)


def test_rule15_newcombe_fagerland_example():
    # 7/34 vs 1/34: 0.019 to 0.34. M. W. Fagerland, S. Lydersen, P. Laake, "Recommended
    # confidence intervals for two independent binomial proportions", Statistical Methods
    # in Medical Research 24 (2015), 224-254, as quoted in the tests of statsmodels
    # (statsmodels/stats/tests/test_proportion.py), where it was checked.
    low, high = newcombe((1, 34, 7, 34))
    assert low == pytest.approx(0.019, abs=0.0005)
    assert high == pytest.approx(0.34, abs=0.005)


@pytest.mark.parametrize(
    ("counts", "confidence", "expected"),
    [
        ((19, 20, 11, 20), 0.95, (-0.611942, -0.132731)),  # the example of the spec
        ((19, 20, 11, 20), 0.90, (-0.581969, -0.179018)),
        ((19, 20, 11, 20), 0.99, (-0.664768, -0.042573)),
        ((15, 20, 13, 20), 0.95, (-0.357361, 0.176272)),
        ((20, 20, 20, 20), 0.95, (-0.161125, 0.161125)),
        ((0, 20, 0, 20), 0.95, (-0.161125, 0.161125)),
        ((18, 20, 3, 6), 0.95, (-0.720604, -0.028519)),
        ((30, 30, 5, 5), 0.95, (-0.434482, 0.113513)),
        ((1, 1, 0, 1), 0.95, (-1.0, 0.122109)),
    ],
)
def test_newcombe_computed_examples(counts: Counts, confidence: float, expected: Interval):
    assert newcombe(counts, confidence) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("confidence", [0.8, 0.95, 0.999])
def test_newcombe_is_built_from_the_wilson_limits(confidence: float):
    # Method 10: the distance to each bound combines the two Wilson distances on the side
    # that makes the difference smaller (new low, old high) or larger (new high, old low).
    for counts in GRID:
        old_passes, old_n, new_passes, new_n = counts
        old, new = old_passes / old_n, new_passes / new_n
        old_low, old_high = wilson(old_passes, old_n, confidence)
        new_low, new_high = wilson(new_passes, new_n, confidence)
        low, high = newcombe(counts, confidence)
        below = math.hypot(new - new_low, old_high - old)
        above = math.hypot(new_high - new, old - old_low)
        assert (low, high) == pytest.approx((new - old - below, new - old + above), abs=1e-9)


def test_newcombe_properties():
    for counts in GRID:
        old_passes, old_n, new_passes, new_n = counts
        low, high = newcombe(counts)
        diff = new_passes / new_n - old_passes / old_n
        assert -1 <= low < high <= 1, counts
        assert low - 1e-12 <= diff <= high + 1e-12, counts
        # Swapping the versions mirrors the interval, and so does counting fails.
        assert newcombe(swap(counts)) == pytest.approx((-high, -low), abs=1e-12), counts
        fails = (old_n - old_passes, old_n, new_n - new_passes, new_n)
        assert newcombe(fails) == pytest.approx((-high, -low), abs=1e-12), counts


def test_more_confidence_gives_a_wider_interval():
    levels = [0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 0.99999]
    for counts in GRID:
        widths = [high - low for low, high in (newcombe(counts, level) for level in levels)]
        assert all(a < b for a, b in itertools.pairwise(widths)), counts


def test_more_runs_give_a_narrower_interval():
    for old, new in itertools.product(range(6), repeat=2):
        intervals = [newcombe((old * f, 5 * f, new * f, 5 * f)) for f in (1, 2, 4, 20, 200)]
        widths = [high - low for low, high in intervals]
        assert all(a > b for a, b in itertools.pairwise(widths)), (old, new)


def test_a_million_runs():
    low, high = newcombe((500_000, 1_000_000, 500_000, 1_000_000))
    # So many runs that the normal approximation is good: z * sqrt(2 * 0.25 / n).
    assert (low, high) == pytest.approx((-0.0013859, 0.0013859), abs=1e-6)


# Rule 8: pass^k


@pytest.mark.parametrize(
    ("passes", "n", "k", "expected"),
    [
        (19, 20, 5, 0.75),  # C(19, 5) / C(20, 5) = 15 / 20
        (11, 20, 5, 462 / 15504),
        (8, 10, 3, 56 / 120),
        (7, 10, 1, 0.7),  # pass^1 is the pass rate
        (20, 20, 5, 1.0),
        (0, 20, 5, 0.0),
        (4, 20, 5, 0.0),  # fewer passes than k
        (5, 20, 5, 1 / 15504),
        (19, 20, 20, 0.0),
        (20, 20, 20, 1.0),
        (3, 3, 5, 1.0),  # k is capped at n
        (2, 3, 5, 0.0),
        (1, 1, 1, 1.0),
        (0, 1, 5, 0.0),
    ],
)
def test_rule08_pass_at_k(passes: int, n: int, k: int, expected: float):
    assert pass_at_k(passes, n, k) == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("k", [1, 5])
def test_rule08_pass_at_k_without_runs(k: int):
    assert pass_at_k(0, 0, k) is None


@pytest.mark.parametrize("k", [1, 2, 5, 8])
@pytest.mark.parametrize("p", [0.1, 0.5, 0.8, 0.95])
def test_rule08_pass_at_k_is_unbiased(p: float, k: int):
    # On average over all outcomes of 8 runs it is exactly p^k. (passes / n) ** k isn't.
    n = 8
    mean = 0.0
    for passes in range(n + 1):
        value = pass_at_k(passes, n, k)
        assert value is not None
        mean += math.comb(n, passes) * p**passes * (1 - p) ** (n - passes) * value
    assert mean == pytest.approx(p**k, rel=1e-9)


def test_rule08_pass_at_k_with_huge_numbers():
    # The binomials have thousands of digits: they don't fit into a float.
    assert pass_at_k(9_999, 10_000, 5_000) == pytest.approx(0.5, rel=1e-9)
    assert pass_at_k(10_000, 10_000, 5_000) == 1


# Rules 1 to 6: the label from the counts

R, B, N, M, X = "REGRESSION", "IMPROVEMENT", "NO_CHANGE", "RUN_MORE", "INSUFFICIENT_DATA"


@pytest.mark.parametrize(
    ("counts", "labels"),
    [
        # Labels for 1, 3, 10 and 50 tests.
        ((19, 20, 11, 20), (R, R, R, M)),
        ((15, 20, 13, 20), (M, M, M, M)),
        ((20, 20, 11, 20), (R, R, R, R)),
        ((20, 20, 14, 20), (R, R, M, M)),
        ((20, 20, 15, 20), (R, M, M, M)),
        ((20, 20, 16, 20), (M, M, M, M)),  # the upper bound is 0.0005
        ((60, 60, 55, 60), (R, N, N, N)),  # significant only alone, but below the margin
        ((5, 5, 0, 5), (R, R, R, R)),
        ((5, 5, 1, 5), (R, R, M, M)),
        ((5, 5, 2, 5), (R, M, M, M)),
        ((5, 5, 5, 5), (M, M, M, M)),
        ((0, 5, 0, 5), (M, M, M, M)),
        ((20, 20, 20, 20), (N, N, N, N)),  # the margin is never held against a corrected bound
        ((0, 20, 0, 20), (N, N, N, N)),
        ((11, 20, 19, 20), (B, B, B, N)),
        ((0, 5, 5, 5), (B, B, B, B)),
        ((18, 20, 3, 6), (R, M, M, M)),
        ((3, 6, 18, 20), (B, N, N, N)),
        ((4, 4, 0, 100), (X, X, X, X)),
        ((100, 100, 0, 4), (X, X, X, X)),
        ((0, 0, 0, 0), (X, X, X, X)),
    ],
    ids=lambda value: "{}of{} {}of{}".format(*value) if isinstance(value[0], int) else "",
)
def test_rules01_to_06_labels(counts: Counts, labels: tuple[str, ...]):
    assert tuple(classify(counts, tests=m) for m in (1, 3, 10, 50)) == labels
    assert classify(counts) == labels[0]


@pytest.mark.parametrize(
    ("counts", "options", "label"),
    [
        ((20, 20, 16, 20), {"confidence": 0.90}, R),
        ((20, 20, 15, 20), {"confidence": 0.99}, M),
        ((15, 20, 13, 20), {"margin": 0.357}, M),  # the lower bound is -0.35736
        ((15, 20, 13, 20), {"margin": 0.358}, N),
        ((5, 5, 5, 5), {"margin": 1}, N),
        ((4, 4, 0, 4), {"min_valid_runs": 4}, R),
        ((5, 5, 0, 5), {"min_valid_runs": 6}, X),
        ((1, 1, 0, 1), {"min_valid_runs": 1}, M),
        ((0, 0, 0, 0), {"min_valid_runs": 1}, X),
    ],
    ids=str,
)
def test_rules01_to_06_settings(counts: Counts, options: dict[str, float], label: str):
    assert classify(counts, **options) == label


@pytest.mark.parametrize("tests", [1, 3, 50])
def test_rules01_to_06_follow_from_the_intervals(tests: int):
    for counts in GRID:
        low, _ = newcombe(counts)
        adjusted_low, adjusted_high = newcombe(counts, 1 - (1 - 0.95) / tests)
        if min(counts[1], counts[3]) < 5:
            expected = X
        elif adjusted_high < 0:
            expected = R
        elif adjusted_low > 0:
            expected = B
        else:
            expected = N if low >= -0.20 else M
        assert classify(counts, tests=tests) == expected, counts


def test_rule04_a_bound_at_the_margin_is_no_change():
    low, _ = newcombe((15, 20, 13, 20))
    assert classify((15, 20, 13, 20), margin=-low) == N
    assert classify((15, 20, 13, 20), margin=-low - 1e-6) == M
