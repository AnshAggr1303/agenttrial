"""Spec 006, rules 14 and 21: how often is the verdict wrong?

Pure math: no files and no agents. Each rate is computed in two ways. The exact way adds up
the binomial probability of every pair of counts, so there is no luck in it. The simulation
flips a coin for each run, as in real life; its seed is the number of the spec and was not
chosen for its result. Where both are used, they must agree within 4 standard errors.

Rule 21 asks the same during an outage of the judge, which hits each call at random and
independently of the others. Only a run that passed its checks needs the judge.
"""

from __future__ import annotations

import itertools
import math
import random
from functools import cache

import pytest

pytestmark = pytest.mark.slow

SEED = 6
SIMULATIONS = 2000


@cache
def label(old_passes: int, old_n: int, new_passes: int, new_n: int, tests: int = 1) -> str:
    # Imported here: until it exists, each test fails by itself.
    from agenttrial.verdict.stats import classify

    return classify(old_passes, old_n, new_passes, new_n, tests=tests)


def exact_rate(p_old: float, p_new: float, n: int, *, tests: int = 1, of: str = "REGRESSION"):
    """The probability of this label for one test with n runs per version."""

    def binomial(p: float) -> list[float]:
        return [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]

    old, new = binomial(p_old), binomial(p_new)
    return math.fsum(
        old[a] * new[b]
        for a in range(n + 1)
        for b in range(n + 1)
        if label(a, n, b, n, tests) == of
    )


def simulated_suites(p_old: float, p_new: float, n: int, *, tests: int = 1) -> float:
    """The share of simulated suites in which at least one test is a REGRESSION."""
    rng = random.Random(SEED)

    def passes(p: float) -> int:
        return sum(rng.random() < p for _ in range(n))

    hits = 0
    for _ in range(SIMULATIONS):
        # A list, not a generator: every suite uses up the same amount of random numbers.
        labels = [label(passes(p_old), n, passes(p_new), n, tests) for _ in range(tests)]
        hits += "REGRESSION" in labels
    return hits / SIMULATIONS


def four_standard_errors(rate: float, simulations: int = SIMULATIONS) -> float:
    return 4 * math.sqrt(rate * (1 - rate) / simulations)


def test_rule14_no_change_is_rarely_called_a_regression():
    exact = exact_rate(0.8, 0.8, 20)
    assert exact == pytest.approx(0.0226, abs=0.00005)
    simulated = simulated_suites(0.8, 0.8, 20)
    assert simulated <= 0.03
    assert simulated == pytest.approx(exact, abs=four_standard_errors(exact))


def test_rule14_a_big_drop_is_found():
    # The bar is 87%, just below the exact rate of 0.8900 that ADR-0002 documents. A bar of
    # 90% would need 21 runs per version.
    exact = exact_rate(0.95, 0.55, 20)
    assert exact == pytest.approx(0.8900, abs=0.00005)
    assert exact >= 0.87
    simulated = simulated_suites(0.95, 0.55, 20)
    assert simulated >= 0.87
    assert simulated == pytest.approx(exact, abs=four_standard_errors(exact))


def test_rule14_a_suite_of_50_tests_rarely_has_a_false_regression():
    per_test = exact_rate(0.8, 0.8, 20, tests=50)
    exact = 1 - (1 - per_test) ** 50
    assert exact == pytest.approx(0.0081, abs=0.00005)
    simulated = simulated_suites(0.8, 0.8, 20, tests=50)
    assert simulated <= 0.05
    assert simulated == pytest.approx(exact, abs=four_standard_errors(exact))


def test_rule14_without_a_correction_50_tests_would_raise_false_alarms():
    # Why there is a correction: two suites out of three would have a false REGRESSION.
    assert 1 - (1 - exact_rate(0.8, 0.8, 20)) ** 50 == pytest.approx(0.6810, abs=0.0005)


@pytest.mark.parametrize("n", [5, 10, 20, 50])
def test_rule14_false_regressions_for_every_pass_rate(n: int):
    # 2.5% is the aim, but a score interval keeps to it only on average. The highest rate
    # at these n is 0.0309, for n = 5. The limit is not a promise for every n: at n = 8 the
    # rate reaches 0.0384, and with 5 runs against 20 it reaches 0.0424.
    rates = {p: exact_rate(p / 100, p / 100, n) for p in range(101)}
    worst = max(rates, key=lambda p: rates[p])
    assert rates[worst] <= 0.032, f"p = {worst / 100}"
    assert rates[0] == rates[100] == 0  # agents that never vary never raise an alarm


@pytest.mark.parametrize("n", [5, 10, 20, 50])
def test_rule14_a_suite_of_50_tests_for_every_pass_rate(n: int):
    for p in range(0, 101, 2):
        per_test = exact_rate(p / 100, p / 100, n, tests=50)
        assert 1 - (1 - per_test) ** 50 <= 0.05, f"p = {p / 100}"


@pytest.mark.parametrize("p", [0.5, 0.8, 0.95])
def test_rule14_improvements_are_the_mirror_image(p: float):
    assert exact_rate(p, p, 20, of="IMPROVEMENT") == pytest.approx(exact_rate(p, p, 20), rel=1e-9)
    better = exact_rate(0.55, 0.95, 20, of="IMPROVEMENT")
    assert better == pytest.approx(exact_rate(0.95, 0.55, 20), rel=1e-9)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ((20, 20, 20, 20), "NO_CHANGE"),
        ((0, 20, 0, 20), "NO_CHANGE"),
        ((19, 20, 11, 20), "REGRESSION"),
        ((15, 20, 13, 20), "RUN_MORE"),
    ],
    ids=str,
)
def test_rule14_known_examples(counts: tuple[int, int, int, int], expected: str):
    assert label(*counts) == expected


# Rule 21: outages of the judge

N = 20
OUTAGES = [0, 0.25, 0.5, 1]
# More than for rule 14, so that a rate of 2.3% is 5 standard errors below the limit of 3%.
OUTAGE_SIMULATIONS = 10_000

Side = tuple[int, int, int]  # passes, valid runs, unjudged runs


@cache
def outage_label(old: Side, new: Side, tests: int = 1, safeguard: bool = True) -> str:
    from agenttrial.verdict.stats import classify

    unjudged = {"old_unjudged": old[2], "new_unjudged": new[2]} if safeguard else {}
    return classify(*old[:2], *new[:2], tests=tests, **unjudged)


@cache
def sides(checks: float, judge: float, down: float) -> list[tuple[Side, float]]:
    """Every outcome of one version's N runs that can happen, with its probability.

    A run passes its checks with probability `checks`. Then the judge's call errors with
    probability `down`; if not, the judge passes the run with probability `judge`.
    """
    unjudged = checks * down
    passed = checks * (1 - down) * judge
    failed = (1 - checks) + checks * (1 - down) * (1 - judge)
    outcomes = [
        ((a, a + b, N - a - b), passed**a * failed**b * unjudged ** (N - a - b) * ways)
        for a in range(N + 1)
        for b in range(N + 1 - a)
        for ways in [math.comb(N, a) * math.comb(N - a, b)]
    ]
    assert math.fsum(chance for _, chance in outcomes) == pytest.approx(1)
    return [(side, chance) for side, chance in outcomes if chance > 0]


def outage_rate(
    of: str,
    checks: tuple[float, float],
    down: tuple[float, float],
    *,
    judge: float = 1,
    tests: int = 1,
    safeguard: bool = True,
) -> float:
    """The probability of this label. The pairs are for the old and the new version."""
    old, new = (sides(p, judge, d) for p, d in zip(checks, down, strict=True))
    return math.fsum(
        x * y
        for one, x in old
        for other, y in new
        if outage_label(one, other, tests, safeguard) == of
    )


def simulated_outage(
    of: str, checks: tuple[float, float], down: tuple[float, float], *, judge: float = 1
) -> float:
    """The share of simulated tests with this label."""
    rng = random.Random(SEED)

    def version(p: float, outage: float) -> Side:
        passes = unjudged = 0
        for _ in range(N):
            passed_checks, no_answer = rng.random() < p, rng.random() < outage
            approved = rng.random() < judge
            unjudged += passed_checks and no_answer
            passes += passed_checks and not no_answer and approved
        failed = N - passes - unjudged
        return passes, passes + failed, unjudged

    hits = 0
    for _ in range(OUTAGE_SIMULATIONS):
        old, new = (version(p, d) for p, d in zip(checks, down, strict=True))
        hits += outage_label(old, new) == of
    return hits / OUTAGE_SIMULATIONS


# The outage that favours each false alarm: of the new version, and of the old one.
FALSE_ALARMS = [("REGRESSION", 1), ("IMPROVEMENT", 0)]


def outage_of(version: int, down: float) -> tuple[float, float]:
    return (0, down) if version else (down, 0)


@pytest.mark.parametrize("down", OUTAGES)
@pytest.mark.parametrize("version", [0, 1], ids=["old", "new"])
@pytest.mark.parametrize("of", ["REGRESSION", "IMPROVEMENT"])
def test_rule21_an_outage_does_not_raise_false_alarms(of: str, version: int, down: float):
    outage = outage_of(version, down)
    exact = outage_rate(of, (0.8, 0.8), outage)
    assert exact <= 0.03
    if (of, version) in FALSE_ALARMS:
        # As without an outage: the safeguard gives back exactly what the outage hid.
        assert exact == pytest.approx(0.0226, abs=0.00005)
    simulated = simulated_outage(of, (0.8, 0.8), outage)
    assert simulated <= 0.03
    assert simulated == pytest.approx(exact, abs=four_standard_errors(exact, OUTAGE_SIMULATIONS))


@pytest.mark.parametrize("down", OUTAGES)
@pytest.mark.parametrize(("of", "version"), FALSE_ALARMS, ids=str)
def test_rule21_nor_at_a_pass_rate_of_70_percent(of: str, version: int, down: float):
    exact = outage_rate(of, (0.7, 0.7), outage_of(version, down))
    assert exact == pytest.approx(0.0265, abs=0.00005)


@pytest.mark.parametrize(
    ("down", "without"), [(0, 0.0226), (0.25, 0.0526), (0.5, 0.1407), (1, 0.3702)]
)
@pytest.mark.parametrize(("of", "version"), FALSE_ALARMS, ids=str)
def test_rule21_why_there_is_a_safeguard(of: str, version: int, down: float, without: float):
    outage = outage_of(version, down)
    exact = outage_rate(of, (0.8, 0.8), outage, safeguard=False)
    assert exact == pytest.approx(without, abs=0.00005)
    # The safeguard only takes labels away.
    assert outage_rate(of, (0.8, 0.8), outage) <= exact


@pytest.mark.parametrize("judge", [1, 0.9, 0.7, 0.5, 0.2, 0])
def test_rule21_for_every_pass_rate_also_with_a_strict_judge(judge: float):
    # The judge passes only this share of the runs that passed their checks. The highest
    # rate is 0.0282, for a judge that passes half of them.
    for of, version, down, p in itertools.product(
        ["REGRESSION", "IMPROVEMENT"], [0, 1], OUTAGES[1:], range(0, 101, 5)
    ):
        exact = outage_rate(of, (p / 100, p / 100), outage_of(version, down), judge=judge)
        assert exact <= 0.03, (of, version, down, p)


@pytest.mark.parametrize("down", OUTAGES)
@pytest.mark.parametrize(("of", "version"), FALSE_ALARMS, ids=str)
def test_rule21_a_strict_judge_simulated(of: str, version: int, down: float):
    outage = outage_of(version, down)
    exact = outage_rate(of, (0.8, 0.8), outage, judge=0.8)
    simulated = simulated_outage(of, (0.8, 0.8), outage, judge=0.8)
    assert simulated == pytest.approx(exact, abs=four_standard_errors(exact, OUTAGE_SIMULATIONS))


@pytest.mark.parametrize("down", OUTAGES[1:])
def test_rule21_an_outage_of_both_versions(down: float):
    for of, judge in itertools.product(["REGRESSION", "IMPROVEMENT"], [1, 0.8]):
        assert outage_rate(of, (0.8, 0.8), (down, down), judge=judge) <= 0.03


@pytest.mark.parametrize("down", OUTAGES)
@pytest.mark.parametrize(("of", "version"), FALSE_ALARMS, ids=str)
def test_rule21_a_suite_of_50_tests_during_an_outage(of: str, version: int, down: float):
    # Without an outage it is 0.0081. This needs the corrected confidence in the safeguard.
    per_test = outage_rate(of, (0.8, 0.8), outage_of(version, down), tests=50)
    assert 1 - (1 - per_test) ** 50 == pytest.approx(0.0081, abs=0.00005)


@pytest.mark.parametrize("down", OUTAGES)
def test_rule21_a_big_drop_is_still_found(down: float):
    # The checks see this drop, so it doesn't need the judge.
    exact = outage_rate("REGRESSION", (0.95, 0.55), (0, down))
    assert exact == pytest.approx(0.8900, abs=0.00005)
    simulated = simulated_outage("REGRESSION", (0.95, 0.55), (0, down))
    assert simulated >= 0.87
    assert simulated == pytest.approx(exact, abs=four_standard_errors(exact, OUTAGE_SIMULATIONS))
