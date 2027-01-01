# Spec 009: PayEase demo agent (issue #9)

**Goal:** a demo anyone can run in under 5 minutes, **with no API key**, that shows every
part of AgentTrial: a real-looking support agent, a prompt change that breaks it, and a
verdict that catches it. A real-LLM mode is optional.

## What to build (all under `examples/payease/`)

- `bank.py`: an in-memory fake bank (accounts, transactions, refunds). No network.
- `tools.py`: `check_txn_status`, `refund`, `get_balance`, `escalate`, each decorated with
  `@agenttrial.tool`, working on the fake bank.
- `brains.py`: how the agent decides what to do:
  - `SimulatedBrain(profile)`: no LLM. Picks tool calls and a reply with fixed
    probabilities from a profile, using a random generator seeded from
    `(version, test_id or first message, run_index)` so results never depend on
    concurrency or run order. Reports made-up tokens and cost, labeled as simulated.
  - `AnthropicBrain(model, prompt_file)`: a real tool-use loop with Claude, behind the
    existing optional extra `agenttrial-ai[anthropic]`, reading `ANTHROPIC_API_KEY` from env.
    (Changed 2027-01-01: the distribution is `agenttrial-ai`.)
- `prompts/v1.md` (careful: always check the transaction before refunding) and
  `prompts/v2.md` (shorter, loses that rule). Used by AnthropicBrain.
- `agent.py`: two agents made with `@agenttrial.agent`: `v1` (version "v1") and `v2`
  (version "v2-shorter-prompt"). Simulated by default; real mode when the env var
  `PAYEASE_BRAIN=anthropic` is set.
- `tests.yaml`: keep the existing tests; make sure they match the tools above.
- `run_demo.py`: runs `run_suite` -> `score_results` -> `decide` -> `diff_paths` and prints
  a plain-text summary per test (label, old vs new passes, path summary, cost change).
  This is a stopgap until the CLI exists.
- `README.md`: how to run it, what each version does, and that simulated mode is not a
  real LLM.

## Rules

1. The simulated profiles must produce, at the default 20 runs and the fixed seeds:
   - `refund_failed_payment`: **REGRESSION** (v1 checks before refunding in about 97% of
     runs; v2 skips the check in about half).
   - `balance_query`: **NO_CHANGE** (both versions near 100%).
   - `unrecognised_debit`: **RUN_MORE** (a small, uncertain drop, e.g. about 85% vs 75%).
   - `diff_paths` gives "skipped check_txn_status" for `refund_failed_payment`.
   These are asserted in tests, so they must be exact for the fixed seeds.
2. Same inputs, same results, every time, on Python 3.11 to 3.13.
3. The simulated demo runs in under 10 seconds and makes no network calls.
4. Real mode is never used in CI. Importing the demo must not need the `anthropic` package.
5. Escalation, balance and refund behavior must make sense for a payments support bot
   (no refund without a matching failed transaction in v1).

## Also in this PR

6. Path diff follow-up: when nothing is notable but the most common path changed, the
   summary says "top path changed" (not "same path"). Update spec 007 to match.

## Done when

`uv run python examples/payease/run_demo.py` prints the three verdicts above, every rule
has an acceptance test, and `./scripts/verify.sh` passes.
