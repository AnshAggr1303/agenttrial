# AgentTrial in CI

This GitHub Actions workflow runs on a pull request and compares the agent on the base branch
(old) with the agent in the pull request (new). It assumes `agent.py`, with an agent named
`bot`, `tests.yaml` and `prompts/` at the root of your repository.

## The workflow

Save it as `.github/workflows/agenttrial.yml` and change the paths to yours.

```yaml
name: AgentTrial

on:
  pull_request:
    paths: ["agent.py", "prompts/**"]

permissions:
  contents: read

jobs:
  trial:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    # Forks get no secrets, so the run could not work there.
    if: github.event.pull_request.head.repo.full_name == github.repository
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.pull_request.base.sha }}
          path: base
          persist-credentials: false
      - uses: actions/checkout@v7
        with:
          path: head # the pull request, merged into the base branch
          persist-credentials: false
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      # Also install what your agent imports, but not your project itself.
      - run: pip install "agenttrial-ai @ git+https://github.com/AnshAggr1303/agenttrial" anthropic
      - run: >
          agenttrial run
          --old base/agent.py:bot --new head/agent.py:bot
          --suite head/tests.yaml
          --judge anthropic:claude-haiku-5-5
          --max-cost 2
          --json report.json
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
      - uses: actions/upload-artifact@v7
        if: always() # the report matters most when the step failed
        with:
          name: agenttrial-report
          path: report.json
```

The command runs above the two checkouts, so it finds no `agenttrial.yaml`. To use the one of
the pull request, add `--config head/agenttrial.yaml`.

The agent must be on the base branch already. The pull request that adds `agent.py` has
nothing to compare with, and the command exits with 2.

## Give each version its own name

The two agents need different `version=` strings:

```python
@agenttrial.agent(version="v2")  # the base branch says "v1"
async def bot(messages): ...
```

A pull request that changes the agent, also only a prompt, has to change the string. With
equal versions the command stops with exit code 2 before any run. That is why `paths` above
lists only the agent's files: a pull request that changes only the tests keeps the version.

## How each version runs

`agenttrial run` loads and runs old and new in two separate processes. Each has its own
modules, `sys.path`, environment variables and current directory.

A version starts in its project root: the nearest folder above its file with `.git` or
`pyproject.toml`. Here these are `base/` and `head/`. If both files have the same root, both
start where you run the command. A copy without `.git` or `pyproject.toml` inside your project
therefore counts as that project. The directories used are printed when they differ, so check
that line. `--old-dir` and `--new-dir` (in `agenttrial.yaml`: `old_dir` and `new_dir`)
override them. They only set where a version starts. If a file has no project root and the two
files are in different folders, the command stops and asks for them.

What an agent prints goes to stderr, and `input()` gets end of file. If a version's process
dies, stops responding or needs more than 5 minutes to load, the command exits with 2 and
gives no verdict.
[The README](../README.md#what-running-in-two-processes-changes) lists all that differs from
running in one process.

## What the two versions share

Both versions still share the installed packages, `PYTHONPATH`, files read by absolute path,
databases, temporary files and network services with their caches. So changed dependencies
are not compared: if the pull request changes them, both versions get the ones you install.

A relative entry in `PYTHONPATH`, say `src`, starts at each version's own directory, so it can
name two different folders.

With two project roots, the command refuses a version that would use the other's code. It
exits with 2 before any run if:

- one version loads a file of the other's checkout;
- both load the same file that is not installed, not part of Python and not AgentTrial, say
  from a third copy of your project named in `PYTHONPATH`;
- a module that the agent loaded is installed and also in a checkout, as `<root>/name` or
  `<root>/src/name`.

It checks again after the runs, for imports made during a run. Then it gives no verdict.

The last case can happen when your project itself is installed: with a `src/` folder, or an
agent file in a subfolder, a version may import the installed copy, not its checkout. So don't
run `pip install .` or `pip install -e .` in the workflow. Install only the dependencies.
Modules next to the agent file always come from its own checkout.

A library of your own that is installed in editable mode (`pip install -e ../shared`) counts as
not installed, as its files are outside `site-packages`. If both versions load it, the command
refuses that too. Install it normally instead.

## Make sure the versions are really different

Each version has its own process. A module-level setting, an environment variable or a change
of directory in one doesn't reach the other. But one file that imports both agents is loaded
whole in each process. Inside each process the two still share settings: if both set
`llm.MODEL = ...` or the same environment variable, or each folder has a module of the same
name, both versions can get the same value.

AgentTrial prints a warning if old and new gave the same replies and called the same tools
with the same arguments in every run. It only catches this when every run is identical, so
with a real model, whose replies vary, it can miss it.

## Two agents in one project

You can also keep both versions in your project and compare two agents, say two prompts or
two models. Then one checkout is enough. This is `agent.py`, with the prompts in
`prompts/v1.md` and `prompts/v2.md`:

```python
from pathlib import Path

import agenttrial
from anthropic import AsyncAnthropic

PROMPTS = Path(__file__).parent / "prompts"
MODEL = "claude-haiku-5-5"


async def reply(messages, prompt, model):
    response = await AsyncAnthropic().messages.create(  # reads ANTHROPIC_API_KEY
        model=model,
        max_tokens=1024,
        system=(PROMPTS / prompt).read_text(encoding="utf-8"),
        messages=[{"role": "user", "content": messages[-1]["text"]}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


@agenttrial.agent(version="v1")
async def old(messages):
    return await reply(messages, "v1.md", MODEL)


@agenttrial.agent(version="v2")
async def new(messages):
    return await reply(messages, "v2.md", MODEL)
```

Run it from the one checkout:

```bash
agenttrial run --old agent.py:old --new agent.py:new
```

In the workflow above, keep only the second checkout without its `path:`, use this command,
and drop `head/` from the other paths. You can then add `tests.yaml` to `paths`.

To try another model, give `new` another model instead of another prompt. A pull request adds
the candidate as `new` next to the current `old`: add `prompts/v2.md` and point `new` at it.
After merging, `new` becomes `old`: the next pull request points `old` at `v2.md` with
`version="v2"`, and adds a `v3` as `new`.

This only catches differences between the two objects. A change in code they share, such as
`reply` above, affects both versions alike and is not seen. The two checkouts above catch it.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | No label in `--fail-on` was found |
| `1` | A label in `--fail-on` was found |
| `2` | Usage, config, suite or agent-loading error, a version's process died, two checkouts would share a project file, or AgentTrial itself failed |
| `130` | Interrupted |

`--fail-on` is repeatable and replaces the default, which is `REGRESSION` and
`INSUFFICIENT_DATA`.

- **Why `INSUFFICIENT_DATA` fails by default:** if nearly every run crashes, say the key is
  wrong or the new version always fails, there is nothing to compare, and the check must not
  turn green. Fewer than 5 valid runs per version are too little, so with `--runs` below 5 the
  command always exits 1, unless `--fail-on` says otherwise.
- **Why `RUN_MORE` doesn't fail by default:** it is not a finding, only too little data to
  rule a drop out, and it is common. Two identical versions that pass 80% of the time get it
  in 62% of cases at 20 runs ([ADR-0002](adr/0002-verdict-statistics.md)). If it matters,
  use more `--runs`, or name all three labels, as the flag replaces the default:
  `--fail-on REGRESSION --fail-on INSUFFICIENT_DATA --fail-on RUN_MORE`.

If the workflow is a required check, know that GitHub leaves a check skipped by `paths`
pending: drop the filter in that case.

## What it costs

Each pull request makes **tests x runs x 2** agent runs: 10 tests at 20 runs are 400 runs,
and a run may be several model requests. With `--judge`, add up to one judge call for every
run of a test that has a `judge` rubric.

`--max-cost` (US dollars) stops starting new runs once the reported cost is above it. It only
works if your agent reports its cost with `agenttrial.record_usage(cost_usd=...)`. The
agents in this guide don't, so the flag in the workflow has no effect until you add that call.
The judge calls are not counted, and runs already going still finish. Set a spending limit at
your model provider too.

## API keys and forks

Store keys as repository secrets (Settings, Secrets and variables, Actions) and pass them
in `env`, as above. Never write one into a file.

GitHub gives no secrets to pull requests from forks (or from Dependabot), so the workflow
skips forks. Don't get around this with `pull_request_target`: it runs with your secrets, and
checking out and running the pull request there executes a stranger's code with them. To try
a fork's change, review it first and then push it to a branch of your own.

## Pin the version

The command above installs the latest `main`. To get the same AgentTrial every time, pin
a commit:

```bash
pip install "agenttrial-ai @ git+https://github.com/AnshAggr1303/agenttrial@<commit-sha>"
```
