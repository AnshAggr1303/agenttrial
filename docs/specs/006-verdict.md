# Spec 006: Verdict engine (Module 6)

**Goal:** for each test, turn "old passed k_o of n_o runs, new passed k_n of n_n runs" into
an honest verdict: REGRESSION, IMPROVEMENT, NO_CHANGE, RUN_MORE or INSUFFICIENT_DATA,
plus pass^k and cost and latency changes. This is AgentTrial's core: it must never call
random noise a regression, and never hide a real one.

## Example

```python
scores = await agenttrial.score_results(results, suite, judge=judge)
verdict = agenttrial.decide(results, scores)  # pure function, no network
t = verdict.tests["refund_failed_payment"]
t.label  # "REGRESSION"
t.old.passes, t.old.valid_runs, t.old.errors  # 19, 20, 0
t.new.passes, t.new.valid_runs, t.new.errors  # 11, 20, 0
t.diff  # -0.40  (new pass rate minus old)
t.ci_low, t.ci_high  # e.g. -0.61, -0.16
t.new.pass_at_k  # pass^k for k=5 (chance 5 runs in a row all pass)
t.cost_change  # +0.08  (new mean cost per run vs old, as a fraction)
verdict.has_regression  # True
```

## Definitions

- **Valid runs** = runs with status pass or fail. Errors are counted, shown, and never
  included in pass rates.
- **Pass rate** p = passes / valid_runs, per version.
- **diff** d = p_new - p_old.
- **CI** = Newcombe's hybrid score interval (method 10, built from Wilson score intervals)
  for d at the test's confidence level. Use `statistics.NormalDist().inv_cdf` for z.
  No scipy or numpy: no new runtime dependency.
- **margin** (delta, default 0.20, configurable): the smallest drop in pass rate the user
  cares about.

## Rules: labels

1. **INSUFFICIENT_DATA** if either version has fewer than `min_valid_runs` valid runs
   (default 5, configurable). Reason says which version and how many errored.
2. **REGRESSION** if ci_high < 0 (a drop, with confidence).
3. **IMPROVEMENT** if ci_low > 0.
4. **NO_CHANGE** if neither, and ci_low >= -margin (any drop is smaller than the margin).
5. **RUN_MORE** otherwise (a drop of at least the margin can't be ruled out). Include
   `runs_needed`: an estimate of valid runs per version that would make the CI half-width
   at most (margin - |d|), using the normal approximation with p floored at 0.05 and capped
   at 0.95; cap the estimate at 1000.
6. **Multiple tests:** with m tests, decide REGRESSION and IMPROVEMENT at confidence
   1 - (1 - confidence)/m (Bonferroni), so a 50-test suite doesn't produce false alarms
   by chance. NO_CHANGE / RUN_MORE use the unadjusted confidence. `correction="none"` turns
   it off. Default confidence 0.95.
7. Every verdict has a one-line `reason` in plain English, e.g.
   "new passes 11/20 vs 19/20; drop of 40 points is beyond noise (95% CI -61 to -16)".

## Rules: numbers alongside the label

8. **pass^k** per version: the unbiased estimate C(passes, k) / C(valid_runs, k), with
   k = `k` (default 5) capped at valid_runs; None when valid_runs is 0.
9. **cost_change**, **latency_change**, **tool_calls_change**: (mean_new - mean_old) /
   mean_old over valid runs that report the value; None when either side has no data or
   mean_old is 0. Also report the raw means.
10. **error_rate** per version, and `error_warning=True` when new's error rate is at least
    0.2 higher than old's (shown, but doesn't change the label).

## Rules: suite level

11. `SuiteVerdict`: `tests`, counts per label, `has_regression`, `has_run_more`,
    `has_insufficient_data`, and the settings used (confidence, margin, correction, k).
12. `decide` is pure and deterministic: same inputs, same output.

## Fix in Module 5 (same PR)

13. In `score_results`: if any deterministic check failed, the run is `"fail"` even if the
    judge call errored (the judge error is still recorded in `error`). Judge outages must
    not turn failures into errors.

## Proving the statistics (required)

14. Add `tests/stats/test_calibration.py`, seeded, pure math (no files, no agents):
    - p_old = p_new = 0.8, n = 20, 2,000 simulated tests: REGRESSION rate <= 3%.
    - p_old = 0.95, p_new = 0.55, n = 20: REGRESSION rate >= 87% (exactly 89.0%, see
      ADR-0002; 90% would need 21 runs).
    - 20/20 vs 20/20 gives NO_CHANGE; 0/20 vs 0/20 gives NO_CHANGE.
    - 50 identical tests (p = 0.8, n = 20) with Bonferroni: chance of any false REGRESSION
      across the suite <= 5%.
    - Known examples: 19/20 -> 11/20 is REGRESSION; 15/20 -> 13/20 is RUN_MORE.
15. Check the Newcombe interval against at least 3 published worked examples (cite the
    source in a code comment).

## What to build

- `src/agenttrial/verdict/stats.py` (Wilson, Newcombe, pass^k, runs_needed),
  `verdict/models.py` (`VersionStats`, `TestVerdict`, `SuiteVerdict`), `verdict/decide.py`.
- Export `decide`, `TestVerdict`, `SuiteVerdict`.
- `docs/adr/0002-verdict-statistics.md`: why Newcombe, why a margin, why Bonferroni,
  why errors are excluded, and the limits (runs are assumed independent).

## Details settled before building

These fill gaps in the rules above. Where a number above can't be right, it says so.

- **Interface:** `decide(results, scores, *, confidence=0.95, margin=0.20, min_valid_runs=5,
  k=5, correction="bonferroni") -> SuiteVerdict`. `confidence` is between 0 and 1 (both
  excluded), `margin` above 0 and at most 1, `min_valid_runs` and `k` are ints of at least
  1, `correction` is `"bonferroni"` or `"none"`; anything else raises `ValueError`.
- **Input:** `scores` must be the scores of exactly these `results`: the same tests, versions
  and run numbers, or `ValueError` names the test. `status` alone decides what is valid.
- **Models:** `VersionStats` has `passes`, `valid_runs`, `errors`, `unjudged`, `pass_rate`, `pass_at_k`,
  `error_rate`, `mean_cost_usd`, `mean_latency_ms`, `mean_tool_calls`. `TestVerdict` has
  `test_id`, `label`, `reason`, `old`, `new`, `diff`, `ci_low`, `ci_high`,
  `adjusted_ci_low`, `adjusted_ci_high`, `runs_needed`, `cost_change`, `latency_change`,
  `tool_calls_change`, `error_warning`. `SuiteVerdict` has `tests` (by test id), `counts`
  (every label, also those at 0), the three `has_*`, and the settings used, including
  `min_valid_runs`. What can't be computed is `None`.
- **Two intervals:** `ci_low` and `ci_high` are at `confidence`. `adjusted_ci_*` are at the
  Bonferroni level, and decide REGRESSION and IMPROVEMENT; with one test, or without
  correction, they are the same. m counts every test in the results, also those with too
  little data. The `reason` shows the interval that decided, with its own confidence level.
- **Order:** rules 1 to 5 in turn. So a drop that is significant only before the correction
  is NO_CHANGE or RUN_MORE by rules 4 and 5; the `reason` then says that the drop is not
  confirmed once all m tests are accounted for.
- **`runs_needed`** is set for RUN_MORE only (but see rule 19): `ceil(z^2 * (v_old + v_new) / w^2)` with
  `v = p * (1 - p)` and p kept within 0.05 to 0.95. If |d| < margin, `w = margin - |d|` and
  z is at `confidence` (rule 5). If |d| >= margin that width is impossible, and what more
  runs can show is a difference, so `w = |d|` and z is at the Bonferroni level. It is always
  more than the valid runs either version already has, except that 1000 stays the cap.
- **Latency** of a run is the sum of its turns' `latency_ms`; **tool calls** is the length
  of `tool_path`. A run that reports no latency or cost is left out of that mean.
- **Exact comparisons:** differences of rates are compared so that float noise can't change a
  result: error rates of 0.1 and 0.3 differ by 0.2 and give a warning.
- **`reason`:** one line. Rounding never makes a bound that excludes 0 look like 0.
- **Improvements** that are significant only before the correction are explained in the
  `reason` in the same way as drops.
- **Example numbers:** 19/20 -> 11/20 has the 95% interval -0.612 to -0.133, so the "-0.16"
  and "-16" above should read -0.13 and -13.

## Safeguard against judge outages

Added after the first review. By rule 13 a run that fails a check stays `"fail"` when the
judge errors, while a run that passed its checks becomes an error and is left out. So an
outage leaves mostly failures, and unchanged versions could get REGRESSION.

16. **Unjudged runs** are runs that passed their checks but whose judge call errored: status
    `"error"` although the Conversation didn't error. `VersionStats.unjudged` counts them;
    they are also part of `errors`, and still not valid runs.
17. **REGRESSION** is only given if it also holds with the unjudged runs of both versions
    counted as passes (and as valid runs).
18. **IMPROVEMENT** is only given if it also holds with them counted as fails, and also with
    them counted as passes. The second is what stops an outage of the *old* version's judge
    calls from showing a false improvement; counting as fails can't do that.
19. If the safeguard takes a label away, the label is RUN_MORE, never NO_CHANGE. The
    `reason` says so, with the label, the number of unjudged runs per version that has any,
    and what to do, e.g. "new passes 6/14 vs 17/20; would be REGRESSION, but 6 new runs
    weren't judged (judge errors); score again". `runs_needed` is None: scoring again
    settles it, not more runs.
20. The safeguard uses the same corrected confidence as rules 2 and 3 (rule 6). It never
    creates a REGRESSION or IMPROVEMENT, comes after rule 1, and changes nothing when there
    are no unjudged runs. `diff`, the intervals and the rates stay those of the valid runs.
21. Calibration, exact and simulated, for identical versions at p = 0.8 and n = 20, with 0,
    25, 50 and 100% of one version's judge calls failing: false REGRESSION <= 3% and false
    IMPROVEMENT <= 3%, whichever version has the outage. A drop from 0.95 to 0.55 is still
    found at >= 87% when the new version's judge calls fail.

## Out of scope

Path diff (Module 7), stopping runs early, the CLI and report formatting.

## Done when

Every rule has an acceptance test, the calibration tests pass, ADR-0002 exists, and
`./scripts/verify.sh` passes.
