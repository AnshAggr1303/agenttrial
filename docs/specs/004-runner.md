# Spec 004: Runner (Module 4)

**Goal:** run every test in a suite N times on the **old** and the **new** version of an
agent, and keep every Conversation, so the verdict engine can compare them.

## Example

```python
import agenttrial

suite = agenttrial.load_suite("examples/payease/tests.yaml")
results = await agenttrial.run_suite(
    suite,
    old=payease_bot_v1,          # objects made by @agenttrial.agent
    new=payease_bot_v2,
    concurrency=5,
    max_cost_usd=2.00,
)
results.tests["refund_failed_payment"].old   # list[Conversation], one per run
results.tests["refund_failed_payment"].new
results.total_cost_usd
```

## What to build

- `src/agenttrial/runner/models.py`: `TestRuns` (`test_id`, `old`, `new`: lists of
  Conversation) and `RunResults` (`run_id`, `started_at`, `finished_at`, `old_version`,
  `new_version`, `tests: dict[str, TestRuns]`, `total_cost_usd`, `stopped_reason`).
- `src/agenttrial/runner/runner.py`: `async def run_suite(...) -> RunResults`.
- `src/agenttrial/runner/store.py`: save and load results on disk.
- Export `run_suite`, `RunResults`, `TestRuns` from `agenttrial/__init__.py`.

## Rules

1. Each test runs `effective_runs` times on **each** version. A test's `input` becomes
   `[{"role": "user", "text": input}]`; `messages` are passed as written.
2. Old and new must have different `agent_version`s, or `run_suite` raises `ValueError`
   before running anything.
3. **Interleave** old and new runs (old #0, new #0, old #1, new #1, ...) so slow APIs,
   rate limits or time of day hit both versions equally. This matters for the statistics.
4. At most `concurrency` runs at once (default 5, must be >= 1), using `asyncio`.
5. Each run has a timeout (`run_timeout_s`, default 120). A timed-out run is kept as an
   errored Conversation with `error` starting `TimeoutError`, never dropped.
6. A run that crashes is kept as an errored Conversation (the SDK already does this).
   One crash never stops the suite.
7. **Budget cap:** `max_cost_usd` (optional). Track summed `cost_usd`; once it passes the
   cap, start no new runs, let running ones finish, and set `stopped_reason="budget"`.
8. If the caller cancels (Ctrl+C), stop starting runs, finish or cancel running ones,
   save what exists, and set `stopped_reason="cancelled"`. Otherwise `stopped_reason=None`.
9. Results are ordered by `run_index` within each test, whatever order runs finished in.
10. Optional `on_progress(done: int, total: int)` callback after each run.
11. **Store:** save to `.agenttrial/runs/<run_id>/` (directory configurable): one JSON file
    per Conversation at `<version>/<test_id>/<run_index>.json` and a `results.json` summary.
    `load_results(path) -> RunResults` reads it back exactly. `run_id` sorts by time
    (e.g. `20261225-140200-<4 random chars>`).
12. No new runtime dependency. Never log conversation contents above DEBUG level.

## Out of scope

Scoring runs, verdicts, the CLI, tool replay, stopping early when the verdict is clear.

## Done when

The example works in a test with two fake agents, every rule has an acceptance test
(use small fake agents with controlled delays, costs and crashes), and
`./scripts/verify.sh` passes.
