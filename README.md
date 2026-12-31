# AgentTrial

**Put every agent change on trial.** Run your agent many times on the old and new
version, and get one verdict per test: **regression**, **improvement**, **no change**,
**run more** or **insufficient data**, plus how its behavior and cost changed.

> Status: pre-alpha. The parts of v0.1 are all in: test suites, the SDK decorators, the
> runner, the evaluators, the verdict engine, the path diff and the CLI with its CI report.

## Why

Agents are random. The same agent can pass a test 15 times out of 20 today and
12 out of 20 tomorrow with nothing changed. A plain pass rate can't tell a real
regression from luck. AgentTrial can. A support bot gets a shorter prompt:

```
  test                   verdict     old    new    change (95% CI)     path                      cost
  refund_failed_payment  REGRESSION  20/20  8/20   -60 pts (-78, -33)  skipped check_txn_status  -44%
  balance_query          NO_CHANGE   20/20  20/20  0 pts (-16, +16)    same path                 -30%
  unrecognised_debit     RUN_MORE    18/20  16/20  -10 pts (-33, +13)  same path                 -29%

  1 regression · 1 run more · 1 no change    total cost $0.23 (simulated)
  judge rubrics were not checked: no judge is configured (--judge)
  saved to .agenttrial/runs/20261231-112947-v34r
  exit 1: REGRESSION found
```

This is real output of the [PayEase demo](examples/payease/README.md). Its agent is
**simulated**: no model is called, and the costs are made up.

## Quickstart

```bash
pip install "agenttrial @ git+https://github.com/AnshAggr1303/agenttrial"
agenttrial init      # writes tests.yaml and agenttrial.yaml, never over your files
```

Install from GitHub: the `agenttrial` package on PyPI is someone else's.

Then write `agent.py` with your old and new agent (this one is a stand-in):

```python
import agenttrial


@agenttrial.agent(version="v1")
async def old(messages):  # a list of {"role": ..., "text": ...}
    return "Hello! How can I help?"


@agenttrial.agent(version="v2")
async def new(messages):
    return "Hi there."
```

Uncomment `old:` and `new:` in `agenttrial.yaml`, describe what good looks like in
`tests.yaml`, and run:

```bash
agenttrial run
```

To try the demo instead, with no API key, clone this repository and run (it exits 1, as above):

```bash
uv sync
uv run agenttrial run --config examples/payease/agenttrial.yaml
```

`--details` says why, and `agenttrial report RUN_DIR` shows a saved run again.
[docs/ci.md](docs/ci.md) runs it on every pull request, and
[docs/json-report.md](docs/json-report.md) describes the `--json` report.

| Exit code | Meaning |
| --- | --- |
| `0` | No label in `--fail-on` was found (default: `REGRESSION`) |
| `1` | A label in `--fail-on` was found |
| `2` | Usage, config, suite or agent-loading error |
| `130` | Interrupted |

## Scoring

`agenttrial run` (in Python: `await score_results(results, suite, judge=...)`) marks every run as pass, fail or error,
with the reason, using the test's `expect` rules and an optional LLM judge. Without a
judge, only the rules are checked.

For the built-in Claude judge, run `pip install anthropic`, set `ANTHROPIC_API_KEY` and pass
`--judge anthropic:claude-haiku-5-5`. From Python you can also pass your own judge: any
object with an async `grade(rubric, conversation)` method that returns a `JudgeResult`.

Judge answers are cached in `.agenttrial/cache`. A custom judge is only cached if it has an
`identity` string that changes with its model or prompt.

## Verdicts

The verdict (in Python: `decide(results, scores)`) compares old and new and gives each test one label:

- `REGRESSION`: the new version passes less often, beyond noise.
- `IMPROVEMENT`: it passes more often, beyond noise.
- `NO_CHANGE`: neither, and a drop of more than 20 points is ruled out.
- `RUN_MORE`: neither, but a drop that big can't be ruled out yet.
- `INSUFFICIENT_DATA`: a version has fewer than 5 runs that passed or failed.

By default each test runs 20 times per version, and `RUN_MORE` is still common at that size.
[ADR-0002](docs/adr/0002-verdict-statistics.md) explains the statistics and their limits.

## Limitations

What the command line doesn't handle yet:

- **Comparing two checkouts** (`old/agent.py`, `new/agent.py`): each side gets its own project
  modules, also through `sys.path` changes made while `agent.py` loads. Imports made during a
  run can fail, or trigger a warning if the function changes `sys.path` itself. If both load
  one file of a checkout, say through `PYTHONPATH`, the command refuses to run. Installed
  packages are shared. Old and new also need different `version=` strings.
- **Environment variables** (say from `load_dotenv()`): each `agent.py` loads with those the
  command started with, but the runs share one environment with the changes of both, and warn
  if these differ. An installed package that sets one on import does so only for the version
  loaded first.
- **A third copy of your project** in `PYTHONPATH`, outside both checkouts, can be used by both
  versions without a warning.
- **Ctrl+C with an async agent that blocks the event loop**, e.g. with `time.sleep`: the first
  one waits until the runs already queued have had their turn. A second one ends the process
  at once.
- **A timed-out agent** that ignores cancellation or blocks a thread can keep the process from
  exiting after a normal run.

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
