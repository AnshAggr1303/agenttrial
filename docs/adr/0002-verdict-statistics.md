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
- **A safeguard against judge outages.** A run that fails a check stays `fail` when the
  judge errors, while a run that passed its checks becomes `error` and is left out
  (spec 006, rule 13). So an outage leaves mostly failures. Without a safeguard, two
  identical versions (p = 0.8, 20 runs) get a false `REGRESSION` 37% of the time if all of
  the new version's judge calls fail, against 2.3% without an outage. So the *unjudged* runs
  (passed their checks, judge errored) are filled in before a change is called real:
  - `REGRESSION` must also hold with them counted as passes.
  - `IMPROVEMENT` must also hold with them counted as passes and as fails. Counting them as
    fails can't stop a false improvement caused by an outage of the old version's calls,
    which stays at 37%; counting them as passes brings it to 2.3%.
  - A label that doesn't hold becomes `RUN_MORE`, with the advice to score again. Good judge
    answers are cached if the judge has an identity, so only the missing ones are asked.

  With it, an outage adds no false alarms: for these versions, with a judge that would pass
  every run, both kinds stay at or below 2.3% at every outage level. A drop from 0.95 to
  0.55 that the checks see is still found 89.0% of the time when the new version's judge
  calls fail.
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

- **The safeguard does not cover everything.** It withholds labels; it can't bring back
  what the judge never said. The figures are exact, at 20 runs per version, for a suite of
  one test, with calls of one version failing at random.
  - *An outage of the old version's judge calls can hide a real drop*, and `error_warning`
    doesn't show it, since it only looks for more errors in the new version. The drop can
    even show as `NO_CHANGE`. With a judge that passes every run:

    | Old calls failing | 0.95 to 0.55 called `REGRESSION` | 0.8 to 0.5 called `NO_CHANGE` |
    | --- | --- | --- |
    | none | 89% | 0.5% |
    | 25% | 77% | 1.6% |
    | 50% | 53% | 4.9% |
    | 75% | 16% | 16% |
    | 100% | 0% | 11% |

    With all calls failing it is mostly `INSUFFICIENT_DATA`.
  - *A drop that only the judge sees* is also found less often when the new version's judge
    calls fail: for a drop from 0.95 to 0.55, 89% of the time without an outage, 66% with 25%
    of the calls failing and 29% with 50%.
  - *A real improvement is mostly withheld* when the new version's judge calls fail. A rise
    from 0.55 to 0.95 is called an `IMPROVEMENT` 89% of the time without an outage, 59% with
    10% of the calls failing and 18.5% with 25%. Otherwise it shows as `RUN_MORE` or
    `NO_CHANGE`.
  - *Calls must fail at random.* If the judge errors exactly on the runs it would have
    failed (say a prompt that makes it crash), a `REGRESSION` can still be wrong.

  So look at the error and unjudged counts of both versions, and score again before trusting
  any label from a run with an outage.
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
