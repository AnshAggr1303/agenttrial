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
    - p_old = 0.95, p_new = 0.55, n = 20: REGRESSION rate >= 90%.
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

## Out of scope

Path diff (Module 7), stopping runs early, the CLI and report formatting.

## Done when

Every rule has an acceptance test, the calibration tests pass, ADR-0002 exists, and
`./scripts/verify.sh` passes.
