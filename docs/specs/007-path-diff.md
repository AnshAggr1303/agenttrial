# Spec 007: Path diff (Module 7)

**Goal:** show *how* an agent's behavior changed between old and new, not just whether its
pass rate changed. Example output: "skipped check_txn_status (95% -> 10% of runs)".

## Example

```python
results = await agenttrial.run_suite(suite, old=bot_v1, new=bot_v2)
diffs = agenttrial.diff_paths(results)  # pure function, no network
d = diffs["refund_failed_payment"]
d.top_old.path, d.top_old.share  # ["check_txn_status", "refund"], 0.95
d.top_new.path, d.top_new.share  # ["refund"], 0.90
d.ops  # [PathOp(op="delete", tools=["check_txn_status"]), PathOp(op="equal", tools=["refund"])]
d.notable  # ["skipped check_txn_status (95% -> 10% of runs)"]
d.summary  # "skipped check_txn_status"
```

## Definitions

- Use **valid runs only** (Conversations whose outcome is not an error), matching the
  verdict engine. Report `old_valid`, `new_valid`, `old_errors`, `new_errors`.
- A run's **path** = `conversation.tool_path` (tool names in call order).
- **Tool rate** = fraction of valid runs where that tool was called at least once.

## Rules

1. **Most common path** per version (`top_old`, `top_new`): the path with the most runs;
   ties broken by shorter path, then alphabetical order, so output is deterministic.
   Include `share` (its fraction of valid runs) and `count`.
2. **ops**: a sequence diff of `top_old.path` -> `top_new.path` (use `difflib.SequenceMatcher`),
   as a list of `PathOp(op, tools)` with op in `equal | delete | insert | replace`
   (`replace` also carries `new_tools`).
3. **tool_rates**: for every tool seen in either version, `ToolRate(tool, old_rate, new_rate,
   change)`, sorted by absolute change, largest first.
4. **notable** (plain-English lines, most important first), only when
   `abs(change) >= min_rate_change` (default 0.3):
   - "skipped X (95% -> 10% of runs)" when the rate dropped
   - "new tool X (0% -> 40% of runs)" when old_rate was 0
   - "calls X more often (20% -> 70% of runs)" otherwise when it rose
   Plus, when both top paths contain tools A and B and their order flipped:
   "now calls B before A". Plus "average tool calls 2.0 -> 3.4" when the mean changed by
   at least 1 call.
5. **summary**: the first notable line shortened to its action (e.g. "skipped
   check_txn_status"). When nothing is notable: "top path changed" if the two most common
   paths differ, else "same path" (`notable` stays empty). This is what the CLI prints
   on the verdict row.
6. If either version has no valid runs: `top_old`/`top_new` may be None, `ops` and
   `notable` are empty, and `summary` explains it (e.g. "no valid runs in new").
7. `diff_paths` is pure and deterministic. No new dependency (difflib is stdlib).

## What to build

- `src/agenttrial/diff/models.py` (`PathStat`, `PathOp`, `ToolRate`, `PathDiff`),
  `src/agenttrial/diff/paths.py` (`diff_paths(results, *, min_rate_change=0.3) ->
  dict[str, PathDiff]`).
- Export `diff_paths`, `PathDiff`.

## Out of scope

Argument-level diffs, the CLI, merging into the verdict object.

## Done when

Every rule has an acceptance test, including one built from the PayEase sample
conversations (good_refund as old, skipped_check as new gives "skipped check_txn_status"),
and `./scripts/verify.sh` passes.
