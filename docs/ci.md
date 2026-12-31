# AgentTrial in CI

This GitHub Actions workflow runs on a pull request and compares the agent on the base branch
with the agent in the pull request. It assumes `agent.py` (with an agent named `bot`),
`tests.yaml` and `prompts/` at the root of your repository. Save it as
`.github/workflows/agenttrial.yml` and change the paths to yours.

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
          ref: ${{ github.event.pull_request.base.sha }}
          path: old
          persist-credentials: false
      - uses: actions/checkout@v7
        with:
          path: new # the pull request, merged into the base branch
          persist-credentials: false
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      # Also install what your agent imports, but not your agent itself.
      - run: pip install "agenttrial @ git+https://github.com/AnshAggr1303/agenttrial" anthropic
      - run: >
          agenttrial run
          --old old/agent.py:bot --new new/agent.py:bot
          --suite new/tests.yaml
          --judge anthropic:claude-haiku-5-5
          --max-cost 2
          --fail-on REGRESSION --fail-on INSUFFICIENT_DATA
          --json report.json
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
      - uses: actions/upload-artifact@v7
        if: always() # the report matters most when the step failed
        with:
          name: agenttrial-report
          path: report.json
```

The settings are all flags here, because the command runs above the two checkouts and so
finds no `agenttrial.yaml`. To use the one in the pull request, pass `--config new/agenttrial.yaml`.

## Give each version its own name

The two agents need different `version=` strings:

```python
@agenttrial.agent(version="v2")  # was "v1" on the base branch
async def bot(messages): ...
```

A pull request that changes the agent, also only a prompt, has to change the string. With
equal versions the command stops with exit code 2 before any run.

## Two checkouts, one environment

`old/` and `new/` each import their own project modules, also those they find through
`sys.path` changes made while `agent.py` loads. Imports made during a run, inside a function,
can fail. If the function changes `sys.path` itself they may work, and you get a warning:
both versions may then have used the same code. If both load one file of a checkout, say
because `PYTHONPATH` names it, the command stops with exit code 2 before any run.

Installed packages are shared by both versions, so don't `pip install` the project that holds
your agent: both sides could then run the same code. If the pull request changes the
dependencies, both versions get the ones you install.

Environment variables are each version's own only while its `agent.py` loads, which starts from
those of the command. The runs share one environment with the changes of both, new's winning, and
you get a warning if these differ. An installed package that sets a variable on import does so
only for the version loaded first.

A third copy of your project in `PYTHONPATH`, outside both checkouts, can be used by both
versions without a warning.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | No label in `--fail-on` was found |
| `1` | A label in `--fail-on` was found |
| `2` | Usage, config, suite or agent-loading error, or AgentTrial itself failed |
| `130` | Interrupted |

`--fail-on` is repeatable and replaces the default, which is `REGRESSION` alone.

- **Why `INSUFFICIENT_DATA` is listed above:** if nearly every run crashes, say the key is
  wrong, there is nothing to compare. By default that exits 0 and the check turns green.
- **Why `RUN_MORE` doesn't fail by default:** it is not a finding, only too little data to
  rule a drop out, and it is common. Two identical versions that pass 80% of the time get it
  in 62% of cases at 20 runs ([ADR-0002](adr/0002-verdict-statistics.md)). If it matters,
  use more `--runs` or add `--fail-on RUN_MORE`.

If the workflow is a required check, know that GitHub leaves a check skipped by `paths`
pending: drop the filter in that case.

## What it costs

Each pull request makes **tests x runs x 2** agent runs: 10 tests at 20 runs are 400 runs,
and a run may be several model requests. With `--judge`, add up to one judge call for every
run of a test that has a `judge` rubric.

`--max-cost` (US dollars) stops starting new runs once the reported cost is above it. It only
sees what your agent reports with `agenttrial.record_usage(cost_usd=...)`, not the judge
calls, and runs already going still finish. Set a spending limit at your model provider too.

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
pip install "agenttrial @ git+https://github.com/AnshAggr1303/agenttrial@<commit-sha>"
```
