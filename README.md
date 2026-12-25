# AgentTrial

**Put every agent change on trial.** Run your agent many times on the old and new
version, and get one verdict per test: **real regression**, **noise**, or **run more**,
plus how its behavior and cost changed.

> Status: pre-alpha. The common format, test suites, the SDK decorators, the runner and
> the evaluators are in; the verdict engine is next.

## Why

Agents are random. The same agent can pass a test 15 times out of 20 today and
12 out of 20 tomorrow with nothing changed. A plain pass rate can't tell a real
regression from luck. AgentTrial can.

```
test_refund_duplicate   REGRESSION   19/20 → 11/20   path: skipped check_txn_status   cost +8%
test_balance_query      NOISE        17/20 → 16/20
test_refund_happy       PASS         20/20 → 20/20
→ exit 1 (1 regression)
```
*(target output for v0.1)*

## Scoring

`await score_results(results, suite, judge=...)` marks every run as pass, fail or error,
with the reason, using the test's `expect` rules and an optional LLM judge. Without a
`judge`, only the rules are checked.

For the built-in `AnthropicJudge`, run `pip install "agenttrial[anthropic]"` and set
`ANTHROPIC_API_KEY`. You can also pass your own judge: any object with an async
`grade(rubric, conversation)` method that returns a `JudgeResult`.

Judge answers are cached in `.agenttrial/cache`. A custom judge is only cached if it has an
`identity` string that changes with its model or prompt.

## Limitations

What the `@agenttrial.agent` and `@agenttrial.tool` decorators don't handle yet:

- **Methods as agents:** `@agent` works on functions only. Wrap a method in a function.
- **Static and class methods as tools:** put `@tool` below `@staticmethod` or `@classmethod`.
- **Generator tools:** the call is recorded, but its result is only the generator's `repr`,
  not the values it yields.
- **`functools.partial` tools** have no name of their own. Use `tool(name="...")(...)`.
- **Tools called from a `threading.Thread` you start yourself** usually aren't recorded,
  because the thread doesn't inherit the run's context. Use `asyncio.to_thread`.
- **Context variables an agent sets** aren't visible to the caller after `.run`.
- **Sync agents can't be interrupted.** After a cancelled or timed-out run, their thread
  goes on until the function returns, and Python can't exit before that. The same goes
  for an async agent that ignores being cancelled.

What `run_suite` doesn't handle yet:

- **Async agents stuck in `asyncio.to_thread`** can make healthy runs time out. Such
  threads can't be interrupted, so they keep occupying asyncio's shared default pool.
  Other async agents that use `asyncio.to_thread` then wait for a free thread, and that
  wait counts as their own time.
- **`asyncio.timeout` around `run_suite`** doesn't raise `TimeoutError`. You get partial
  results with `stopped_reason` `"cancelled"`.

## Roadmap

| Version | Goal |
| --- | --- |
| v0.1 | Prove it: YAML tests, N runs old vs new, statistical verdict, path diff, cost, CLI + CI |
| v0.2 | Make it cheap: replay tool results, stop runs early, calibrated judges |
| v0.3 | Close the loop: import traces, failures become tests, fix proposals |
| v1.0 | Autopilot: run on an agent copy, cost optimizer, auto-rollback, cloud |

## Develop

```bash
uv sync               # create .venv and install dev tools
uv run pre-commit install
./scripts/verify.sh   # lint, format, types, tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and the design decisions in [docs/adr](docs/adr).

## License

[Apache 2.0](LICENSE)
