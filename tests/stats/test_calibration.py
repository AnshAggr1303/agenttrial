"""Spec 006, rule 14: how often is the verdict wrong?

Pure math: no files and no agents. Each rate is computed in two ways. The exact way adds up
the binomial probability of every pair of counts, so there is no luck in it. The simulation
flips a coin for each run, as in real life; its seed is the number of the spec and was not
chosen for its result. Where both are used, they must agree within 4 standard errors.
"""

from __future__ import annotations

import math
import random
from functools import cache

import pytest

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


def four_standard_errors(rate: float) -> float:
    return 4 * math.sqrt(rate * (1 - rate) / SIMULATIONS)


def test_rule14_no_change_is_rarely_called_a_regression():
    exact = exact_rate(0.8, 0.8, 20)
    assert exact == pytest.approx(0.0226, abs=0.00005)
    simulated = simulated_suites(0.8, 0.8, 20)
    assert simulated <= 0.03
    assert simulated == pytest.approx(exact, abs=four_standard_errors(exact))


def test_rule14_a_big_drop_is_found():
    # Rule 14 asks for a rate of at least 90%. That can't hold: the exact rate is 0.8900, so
    # a simulation would reach 90% only with a lucky seed. The user is deciding on that bar,
    # so it is left out here on purpose. Don't look for a seed that reaches it.
    exact = exact_rate(0.95, 0.55, 20)
    assert exact == pytest.approx(0.8900, abs=0.00005)
    simulated = simulated_suites(0.95, 0.55, 20)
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
