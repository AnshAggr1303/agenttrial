# Spec 003: Test suite loader (Module 3)

**Goal:** users describe what "good" looks like in a `tests.yaml` file, and
AgentTrial loads it into typed, validated objects the runner and evaluators use.

## Example file (`examples/payease/tests.yaml`)

```yaml
suite: payease
defaults:
  runs: 20              # runs per version per test
tests:
  - id: refund_failed_payment
    input: "My Rs 1500 payment failed but the money got deducted"
    expect:
      tools_in_order: [check_txn_status, refund]   # must appear in this order
      tools_not_called: [escalate]
      max_tool_calls: 4
      args:
        refund: {amount: 1500}                     # refund must be called with these args
      reply_contains: ["refund"]                   # case-insensitive
    judge: "Confirms the refund amount and stays polite"   # optional, for the LLM judge
    runs: 20                                       # overrides defaults.runs

  - id: balance_query
    messages:                                      # multi-turn instead of `input`
      - {role: user, text: "What's my balance?"}
    expect:
      tools_in_order: [get_balance]
```

## What to build

- `src/agenttrial/suite/models.py`: Pydantic models `TestSuite`, `TestCase`, `Expect`
  (same strict style as `format/models.py`: unknown fields rejected).
- `src/agenttrial/suite/loader.py`: `load_suite(path) -> TestSuite`.
- Export `TestSuite`, `TestCase`, `Expect`, `SuiteError`, `load_suite` from
  `agenttrial/__init__.py`.
- Add `examples/payease/tests.yaml` (the example above, plus 1 more test).
- Add `pyyaml` as a runtime dependency (and `types-PyYAML` as a dev dependency).

## Rules

1. A test has exactly one of `input` (string) or `messages` (list of `{role, text}`).
2. Test `id`s are unique, non-empty, and use only letters, digits, `_` and `-`.
3. `runs` is an integer from 1 to 1000; a test's `runs` overrides `defaults.runs`;
   with neither, runs = 20. (With 10, even 10/10 against 10/10 can't give NO_CHANGE:
   see ADR-0002.)
4. `expect` is optional; every field inside it is optional. `max_tool_calls >= 0`.
5. A tool can't be in both `tools_in_order` and `tools_not_called`.
6. `TestCase.effective_runs` returns the resolved number of runs.
7. Errors are clear: a bad file raises `SuiteError` whose message names the file,
   the test id (when known) and the field. Missing file, invalid YAML and an empty
   `tests` list each give a readable `SuiteError`, never a raw traceback.
8. Use `yaml.safe_load` only.
9. A key repeated in the same YAML mapping, at any level, is a `SuiteError` that names
   the key, its line and the test id (when known). Overriding a key that came from a
   merge (`<<`) is not a repeat.
   An alias that makes a value contain itself is a `SuiteError` too.
10. Duplicate test ids are reported even when the file has other validation errors.
11. Tool names in `expect` (`tools_in_order`, `tools_not_called`, keys of `args`) are
    non-empty.
12. A path the OS can't accept (e.g. one with a null byte) raises `SuiteError`.

## Out of scope

Running tests, scoring them, the CLI, and `agenttrial.yaml` config. Those come next.

## Done when

`load_suite("examples/payease/tests.yaml")` returns a `TestSuite` with resolved runs,
every rule above has an acceptance test, and `./scripts/verify.sh` passes.
