# AgentTrial in CI

This GitHub Actions workflow runs on a pull request and compares two agents of your project:
`old`, what you have now, and `new`, the change you propose. It assumes `agent.py`,
`tests.yaml` and `prompts/` at the root of your repository.

## Both versions in one file

Old and new must be two agents in one file. They share their code and differ only in what you
are trying out, here the prompt file. This is `agent.py`, with the prompts in `prompts/v1.md`
and `prompts/v2.md`:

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

To try another model, give `new` another model instead of another prompt. The two `version=`
strings must differ, or the command stops with exit code 2 before any run.

A pull request adds the candidate as `new` next to the current `old`: add `prompts/v2.md` and
point `new` at it. After merging, `new` becomes `old`: the next pull request points `old` at
`v2.md` with `version="v2"`, and adds a `v3` as `new`.

This only catches differences between the two objects. A change in code they share, such as
`reply` above, affects both versions alike and is not seen.

If your versions are in two files or folders, write one file that imports both, say
`from bots.v1.agent import old` and `from bots.v2.agent import new`, and name that file for
`--old` and `--new`. Let each version import its own modules by full or relative name
(`from .prompts import ...`).

## Make sure the versions are really different

Agents in one file share the process, also when they are imported from two folders. If both
set something in a shared module (`llm.MODEL = ...`) or the same environment variable, or
each folder has a module of the same name, both versions get the same value: the one set
last, or the one loaded first. So pass settings with each call, as `reply` above takes
`prompt` and `model`, and don't keep them in module-level variables.

AgentTrial prints a warning if old and new gave the same replies and called the same tools
with the same arguments in every run. It only catches this when every run is identical, so
with a real model, whose replies vary, it can miss it.

## The workflow

Save it as `.github/workflows/agenttrial.yml` and change the paths to yours.

```yaml
name: AgentTrial

on:
  pull_request:
    paths: ["agent.py", "prompts/**", "tests.yaml", ".github/workflows/agenttrial.yml"]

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
          persist-credentials: false
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      # Also install what your agent imports.
      - run: pip install "agenttrial-ai @ git+https://github.com/AnshAggr1303/agenttrial" anthropic
      - run: >
          agenttrial run
          --old agent.py:old --new agent.py:new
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

Comparing two checkouts, say the base branch against the pull request, isn't supported yet:
the command stops with exit code 2. Python keeps one module per name, so the two checkouts
could silently share code. Follow
[issue #24](https://github.com/AnshAggr1303/agenttrial/issues/24).

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | No label in `--fail-on` was found |
| `1` | A label in `--fail-on` was found |
| `2` | Usage, config, suite or agent-loading error, or AgentTrial itself failed |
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
`agent.py` above doesn't, so the flag in the workflow has no effect until you add that call.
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
