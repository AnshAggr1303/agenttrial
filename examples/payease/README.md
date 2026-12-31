# PayEase demo

A support bot for a made-up payments app, in an old and a new version. The new one has a
shorter prompt that lost one rule: check a payment before refunding it. AgentTrial runs
both 20 times per test and says what changed.

## Run it

From the root of the repository, with no API key:

```bash
uv sync
uv run agenttrial run --config examples/payease/agenttrial.yaml
```

It prints a verdict table and ends with exit code 1, because it finds a regression. Add
`--details` to see why.

The same with the Python API:

```bash
uv run python examples/payease/run_demo.py
```

```
PayEase demo, simulated brain (not a real LLM; tokens and costs are made up)
old: v1   new: v2-shorter-prompt

refund_failed_payment  REGRESSION         20/20 -> 8/20   path: skipped check_txn_status  cost -44%
balance_query          NO_CHANGE          20/20 -> 20/20  path: same path                 cost -30%
unrecognised_debit     RUN_MORE           18/20 -> 16/20  path: same path                 cost -29%

Runs saved in .agenttrial/runs/20261231-102441-5z8h
```

The new version is cheaper, and it refunds without looking. Every run is saved under
`.agenttrial/runs` in the directory you ran it from.

## The versions

| | `v1` | `v2-shorter-prompt` |
| --- | --- | --- |
| Failed payment | checks first in about 97% of runs; otherwise asks a colleague | checks first in about 50%; otherwise refunds without looking |
| Balance | looks it up in 99.5% | looks it up in 99% |
| Payment the customer never made | escalates in about 85% | escalates in about 75% |

## Simulated mode is not a real LLM

By default no model is called. The bot picks its tool calls and replies with the
probabilities above, and its tokens and costs are made up. It shows how AgentTrial works,
not how any model behaves.

The random choices are seeded from the version, the test and the run number, so you get
the same results every time. The seed (`SEED` in `brains.py`) was chosen so that the demo
shows one verdict of each kind. Another seed can give other labels: about a third of them
do at 20 runs. That is what `RUN_MORE` is for: some differences are too small to decide on
with so few runs.

## Real mode

The same bot with Claude as its brain, following `prompts/v1.md` and `prompts/v2.md`:

```bash
uv sync --extra anthropic
export ANTHROPIC_API_KEY=...
PAYEASE_BRAIN=anthropic uv run agenttrial run --config examples/payease/agenttrial.yaml
```

- It makes 120 conversations, several requests each, and **costs money**.
- It checks only the `expect` rules of `tests.yaml`. To also use the LLM judge, add
  `--judge anthropic:claude-haiku-5-5`, which costs more.
- The verdicts can be different from the ones above, and from one time to the next.
- The cost column says `n/a`: only tokens are recorded, as the demo has no price list.

## Files

- `bank.py`, `tools.py`: the fake bank and the four tools the bot can call.
- `brains.py`: the simulated brain and the Claude one.
- `agent.py`: the two versions, as `@agenttrial.agent`.
- `tests.yaml`: what "good" looks like.
- `agenttrial.yaml`: the settings of `agenttrial run`.
- `run_demo.py`: the same with the Python API: runs, scores, decides and prints.
