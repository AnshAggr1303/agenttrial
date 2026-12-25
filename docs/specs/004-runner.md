# Spec 004: Runner (Module 4)

**Goal:** run every test in a suite N times on the **old** and the **new** version of an
agent, and keep every Conversation, so the verdict engine can compare them.

## Example

```python
import agenttrial

suite = agenttrial.load_suite("examples/payease/tests.yaml")
results = await agenttrial.run_suite(
    suite,
    old=payease_bot_v1,  # objects made by @agenttrial.agent
    new=payease_bot_v2,
    concurrency=5,
    max_cost_usd=2.00,
)
results.tests["refund_failed_payment"].old  # list[Conversation], one per run
results.tests["refund_failed_payment"].new
results.total_cost_usd
```

## What to build

- `src/agenttrial/runner/models.py`: `TestRuns` (`test_id`, `old`, `new`: lists of
  Conversation) and `RunResults` (`run_id`, `started_at`, `finished_at`, `old_version`,
  `new_version`, `tests: dict[str, TestRuns]`, `total_cost_usd`, `stopped_reason`).
- `src/agenttrial/runner/runner.py`: `async def run_suite(suite, *, old, new, concurrency=5,
  run_timeout_s=120, max_cost_usd=None, on_progress=None, runs_dir=".agenttrial/runs")
  -> RunResults`.
- `src/agenttrial/runner/store.py`: save and load results on disk.
- Export `run_suite`, `RunResults`, `TestRuns` from `agenttrial/__init__.py`.

## Rules

1. Each test runs `effective_runs` times on **each** version. A test's `input` becomes
   `[{"role": "user", "text": input}]`; `messages` are passed as written.
2. Old and new must have different `agent_version`s, or `run_suite` raises `ValueError`
   before running anything. So do an invalid `concurrency`, `run_timeout_s` (must be finite
   and > 0) or `max_cost_usd` (finite and >= 0). An `old` or `new` that `@agenttrial.agent`
   didn't make raises `TypeError`.
3. **Interleave** old and new runs (old #0, new #0, old #1, new #1, ...) so slow APIs,
   rate limits or time of day hit both versions equally. This matters for the statistics.
4. At most `concurrency` runs at once (default 5, must be >= 1), using `asyncio`.
   - Sync agents run on threads owned by `run_suite`, shut down when the suite ends.
     Without stuck threads (rule 5) a suite never has more than `concurrency` of them.
5. Each run has a timeout (`run_timeout_s`, default 120). A timed-out run is kept as an
   errored Conversation with `error` starting `TimeoutError`, never dropped.
   - It keeps the tool calls, tokens and cost recorded so far, so the budget counts them.
   - Only the agent's own time counts, not waiting for a thread. A sync agent can't be
     interrupted, so its thread goes on; that must never delay or time out other runs.
     Python can't exit before such a thread ends (see README, Limitations).
   - A thread stuck after a timeout retires its whole pool, and later runs get a fresh
     pool of `concurrency` threads. Besides the stuck threads, healthy runs still finishing
     in the retired pool, and its idle threads that are just ending, can then briefly be
     extra. There are never more than 2 * `concurrency` threads plus the stuck ones,
     however many runs there are.
   - At most `concurrency` runs are active at once in any case (a timed-out run no longer
     counts).
   - An async agent is cancelled and gets 5 seconds to clean up, then the runner moves on.
     Whatever it does after the timeout, the run stays a timeout.
6. A run that crashes is kept as an errored Conversation (the SDK already does this).
   One crash never stops the suite. If the runner itself fails (`AgentRunError`, a full
   disk), it cancels the running runs and raises: that is not the agent's fault. The
   conversations saved so far stay on disk, without a `results.json`.
7. **Budget cap:** `max_cost_usd` (optional). Track summed `cost_usd`; once it passes the
   cap (is above it), start no new runs, let running ones finish, and set
   `stopped_reason="budget"`. If no runs were left to start, the suite is complete and
   `stopped_reason` stays `None`. A run without a reported cost counts as 0.
   Checking the budget takes constant time per run, so large suites stay fast.
8. If the caller cancels (Ctrl+C), stop starting runs, finish or cancel running ones,
   save what exists, and set `stopped_reason="cancelled"`. Otherwise `stopped_reason=None`.
   `run_suite` cancels the running runs, leaves them out, and **returns** the partial
   results instead of raising `CancelledError`. Agents get the same 5 seconds to clean up.
   Tests that never ran have empty lists.
   Only cancellation requests that arrive during `run_suite` are cleared; ones the caller
   already had are kept.
9. Results are ordered by `run_index` within each test, whatever order runs finished in.
10. Optional `on_progress(done: int, total: int)` callback after each run. `total` counts both
    versions. If the callback raises, the error type is logged and the suite goes on.
11. **Store:** save to `.agenttrial/runs/<run_id>/` (directory configurable): one JSON file
    per Conversation at `<version>/<test_id>/<run_index>.json` and a `results.json` summary.
    `load_results(path) -> RunResults` reads it back exactly. `run_id` sorts by time
    (e.g. `20261225-140200-<4 random chars>`).
    - Each Conversation is written when its run ends, `results.json` last.
    - `run_id` and the timestamps are in UTC. An existing run directory is never reused.
    - A version or test id that isn't a safe file name (e.g. `feature/x`, `..`, very long),
      or that only differs in case from its neighbour, gets a safe and unique one.
      Nothing is ever written outside the run directory.
    - A missing or damaged file makes `load_results` raise `ValueError` naming the file.
      A `results.json` counts as damaged if the run numbers within a test's `old` or `new`
      list are not strictly increasing (repeated or out of order). Gaps are fine.
    - `load_results` is imported from `agenttrial.runner`.
12. No new runtime dependency. Never log conversation contents above DEBUG level.

## Out of scope

Scoring runs, verdicts, the CLI, tool replay, stopping early when the verdict is clear.

## Done when

The example works in a test with two fake agents, every rule has an acceptance test
(use small fake agents with controlled delays, costs and crashes), and
`./scripts/verify.sh` passes.
