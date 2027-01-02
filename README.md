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

This is real output of the [PayEase demo](https://github.com/AnshAggr1303/agenttrial/blob/main/examples/payease/README.md). Its agent is
**simulated**: no model is called, and the costs are made up.

## Quickstart

```bash
pip install agenttrial-ai
agenttrial init      # writes tests.yaml and agenttrial.yaml, never over your files
```

On PyPI the name is `agenttrial-ai`: the package called `agenttrial` there is someone else's.
You still `import agenttrial` and run `agenttrial`.

Then write `agent.py` with your old and new agent, each with its own `version=` (these are
stand-ins, both in one file):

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
[docs/ci.md](https://github.com/AnshAggr1303/agenttrial/blob/main/docs/ci.md) runs it on every pull request, and
[docs/json-report.md](https://github.com/AnshAggr1303/agenttrial/blob/main/docs/json-report.md) describes the `--json` report.

| Exit code | Meaning |
| --- | --- |
| `0` | No label in `--fail-on` was found (default: `REGRESSION`, `INSUFFICIENT_DATA`) |
| `1` | A label in `--fail-on` was found |
| `2` | Usage, config, suite or agent-loading error, a version's process died, or two checkouts would share a project file |
| `130` | Interrupted |

Because `INSUFFICIENT_DATA` is in the default, a new version that always crashes fails. So do
fewer than 5 valid runs per version: with `--runs` below 5 the command always exits 1, unless
`--fail-on` says otherwise.

## Two checkouts, folders or files

`--old` and `--new` can also name two files, two folders or two checkouts, say the base branch
and a pull request:

```bash
agenttrial run --old base/agent.py:bot --new head/agent.py:bot --suite head/tests.yaml
```

`agenttrial run` loads and runs each version in a process of its own. Each has its own modules,
`sys.path`, environment variables and current directory, also when both are in one file.

A version starts in its project root: the nearest folder above its file with `.git` or
`pyproject.toml`. If both have the same root, both start where you run the command. A copy
without `.git` or `pyproject.toml` inside your project therefore counts as that project. The
directories used are printed when they differ. `--old-dir` and `--new-dir` (in
`agenttrial.yaml`: `old_dir` and `new_dir`) override them. If a file has no project root and
the two files are in different folders, the command asks for these two.

Both versions still share the installed packages, `PYTHONPATH`, files read by absolute path,
databases and network services. So changed dependencies are not compared: both versions get
what is installed. Don't install your project itself when you compare two checkouts: a version
could import the installed copy. [docs/ci.md](https://github.com/AnshAggr1303/agenttrial/blob/main/docs/ci.md#what-the-two-versions-share) says when
the command refuses that, and what else it refuses.

## Make sure the versions are really different

Each version has its own process. A module-level setting, an environment variable or a change
of directory in one doesn't reach the other. But one file that imports both agents is loaded
whole in each process. Inside each process the two still share settings: if both set
`llm.MODEL = ...` or the same environment variable, or each folder has a module of the same
name, both versions can get the same value. So pass settings with each call, or name the two
files directly in `--old` and `--new`.

`agenttrial run` prints a warning if old and new gave the same replies and called the same
tools with the same arguments in every run. It only catches this when every run is
identical, so with a real model, whose replies vary, it can miss it.

## What running in two processes changes

- What an agent prints goes to stderr, not stdout.
- `input()` in an agent gets end of file.
- After Ctrl+C agents get 4 seconds to clean up, and the command normally ends within 5 seconds.
  It can take longer if very large tool results, high concurrency and dozens of key variables
  come together. A second Ctrl+C ends it at once.
- If a version's process dies (a crash, out of memory, `os._exit`, `SystemExit` in a run), or
  is killed because it stopped responding or needed more than 5 minutes to load, the command
  exits with 2 and gives no verdict. The runs saved so far stay on disk.
- A file with both agents is run twice. The two no longer share a cache or a rate limiter.
- An import finder that is installed in the command's own process isn't seen by the versions.

This is about the command. `run_suite` in Python still runs both agents in your process.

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
[ADR-0002](https://github.com/AnshAggr1303/agenttrial/blob/main/docs/adr/0002-verdict-statistics.md) explains the statistics and their limits.

## Limitations

What the command line doesn't handle yet:

- **Dependencies:** both versions use the same installed packages, so a change in them is not
  compared.
- **Shared code it can't see:** data files read by absolute path, code run with `exec`, and
  shared databases or temporary files are not checked.
- **Leftover processes:** a subprocess that starts its own session can outlive the command.
- **Cost:** each version is a new Python process. This adds some start-up time, and memory is
  used twice.
- **Windows** is untested. There, killing a version's process would not kill its subprocesses.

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
  for an async agent that ignores being cancelled. (`agenttrial run` kills its version's
  process after 4 seconds.)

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

See [CONTRIBUTING.md](https://github.com/AnshAggr1303/agenttrial/blob/main/CONTRIBUTING.md) and the design decisions in [docs/adr](https://github.com/AnshAggr1303/agenttrial/tree/main/docs/adr).

## License

[Apache 2.0](https://github.com/AnshAggr1303/agenttrial/blob/main/LICENSE)
