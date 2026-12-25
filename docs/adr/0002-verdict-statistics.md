# ADR-0002: How the verdict is decided

**Status:** Accepted · **Date:** 2026-12-26

## Context
Agents are random, so the pass rate moves between two runs of the same version. For each
test we have "old passed k of n, new passed k of n", usually with a small n and pass
rates near 0 or 1. The verdict must not call luck a regression, and must not hide a real
one (spec 006).

## Decision
We compute a confidence interval for the difference "new pass rate minus old": the range
of real differences that fit what we saw. An interval entirely below 0 is a `REGRESSION`,
one entirely above 0 an `IMPROVEMENT`. Otherwise it is `NO_CHANGE` if it rules out a drop
larger than the margin, and `RUN_MORE` if it doesn't. A version with fewer than 5 valid
runs gives `INSUFFICIENT_DATA`. The defaults are 95% confidence and a margin of 0.20
(20 points of pass rate).

- **Newcombe's hybrid score interval** (method 10, built from Wilson score intervals):
  R. G. Newcombe, *Statistics in Medicine* 17 (1998), 873-890. It behaves well with few
  runs and with rates near 0 or 1, where the simple interval breaks down: with 20/20
  against 20/20 the simple one has zero width, which claims certainty. It needs only the
  standard library.
- **A margin.** Without one, "no significant difference" would be read as "nothing
  changed", although there may just be too little data. `NO_CHANGE` has to be earned by
  ruling out a drop we care about; until then the answer is `RUN_MORE`.
- **Bonferroni correction.** Each test is another chance for a false alarm: without a
  correction, a suite of 50 unchanged tests (p = 0.8, 20 runs) has a 68% chance of at
  least one false `REGRESSION`. With m tests, `REGRESSION` and `IMPROVEMENT` are decided
  at confidence 1 - 0.05/m. `NO_CHANGE` and `RUN_MORE` stay at 95%. Holm's method is
  planned as a replacement (issue #14).
- **Errors are left out of pass rates.** A run that crashed, or that the judge couldn't
  grade, says nothing about whether the answer was good. Errors are counted and shown,
  with a warning when the new error rate is at least 20 points above the old one.
- **pass^k**, the chance that k runs in a row all pass, is estimated as
  C(passes, k) / C(valid runs, k). This is unbiased, while (pass rate)^k is too high on
  average. For 19/20 and k = 5 it gives 0.75, not 0.77.

## What users will see
All numbers are exact, at 95% confidence and margin 0.20. p is the real pass rate, and
"runs" means valid runs per version.

**`RUN_MORE` is common at 20 runs.** Two identical versions that both pass 80% of the time:

| Runs | `NO_CHANGE` | `RUN_MORE` |
| --- | --- | --- |
| 20 | 34% | 62% |
| 50 | 68% | 27% |
| 100 | 92% | 3% |

**A perfect score on both sides needs at least 16 runs** for `NO_CHANGE`. With 10 it is
always `RUN_MORE`. That is why the default is 20 runs.

**Big suites detect less.** How often a drop from 0.95 to 0.55 is called a `REGRESSION`:

| Tests in the suite | Caught at 20 runs | Runs needed for 90% |
| --- | --- | --- |
| 1 | 89.0% | 21 |
| 3 | 75% | 28 |
| 10 | 54% | 34 |
| 50 | 33% | 44 |

The calibration test asks for at least 87% with one test. A missed drop like this shows as
`RUN_MORE`, almost never as `NO_CHANGE` (0.02%).

**False alarms** at 20 runs and p = 0.8: 2.3% for one test, and 0.8% for any false
`REGRESSION` in a suite of 50.

Adaptive runs, which add runs only to undecided tests, are planned (issue #15).

## Alternatives
- **The simple (Wald) interval.** Rejected: wrong with few runs and rates near 0 or 1.
- **Fisher's exact test.** Rejected: it gives a yes or no about "any difference", not an
  interval to hold against the margin, and it is conservative with few runs.
- **Comparing pass rates directly.** Rejected: 17/20 against 16/20 would be a regression.
- **Bayesian methods.** Rejected: users would have to accept a prior, and the result is
  harder to explain.

## Consequences
The limits to know about:

- **A judge outage can cause a false `REGRESSION`.** While the judge is down, a run that
  failed a check stays `fail`, but a run that passed its checks becomes `error` and is left
  out (spec 006, rule 13), so the runs that remain are mostly or entirely failures. Take two
  identical versions, 20 runs each, a suite of one test, a judge that would pass every run,
  and calls that fail for the new version only. With a check pass rate of 0.8, the chance of
  a false `REGRESSION` is 2.3% without an outage, 3.3% if 10% of the calls fail, 5.3% at
  25%, 14% at 50% and 37% at 100%. With 0.7 it reaches 76% at 100%. An outage during the old
  version's judge calls works the other way: it can hide a regression or show a false
  `IMPROVEMENT`. So check `error_warning` and the error counts, recheck a `REGRESSION` that
  has the warning, and score again after the outage (good judge answers are cached if the
  judge has an identity, so only the missing ones are asked again). Outages that add less
  than 20 points of errors give no warning. This only concerns tests that have both checks
  and a judge.
- **Runs are assumed independent.** Identical runs share one cached judge answer
  (spec 005), so one wrong judge answer counts for several runs. Rate limits or outages
  that hit several runs together also break independence.
- **The intervals are approximate, not exact.** The worst false `REGRESSION` rate for one
  test, over all pass rates, is 2.7% with 20 valid runs on each side, 3.8% with 8 on each
  side and 4.2% with 5 against 20.
- **Very unequal counts weaken the suite limit.** Bonferroni divides the nominal error, so
  a 5% limit for the whole suite isn't guaranteed. With 50 tests all at the worst pass
  rate, the chance of a false `REGRESSION` can reach 10% with 5 against 20 valid runs and
  13% with 5 against 50, compared with 2.1% with 20 against 20. Many errors on one side
  cause this, which is one more reason to heed the error warning.
- **Excluding errors can hide a version that crashes on just the hard cases.** Hence the
  warning.
- **A real drop of exactly the margin** is called `NO_CHANGE` up to about 4% of the time at
  20 runs.
- **`runs_needed` is a rough estimate.** For a drop close to the margin it goes up to its
  cap of 1000. From the margin on, it estimates the runs that would show a difference,
  which gives only about an even chance of a clear answer. It can be too low as well as too
  high: for 5/5 against 5/5 it says 10 runs although 16 are needed, and for 17/20 to 14/20
  it says 519, although the same rates at 80 runs (68/80 to 56/80) are already a
  `REGRESSION`.
- **Don't keep looking until it is significant.** Adding runs, checking again and stopping
  at the first `REGRESSION` raises the false alarm rate.
