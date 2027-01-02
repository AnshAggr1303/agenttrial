# Changelog

## 0.1.0a1

First alpha release: run an agent many times on an old and a new version and get one verdict
per test.

- Test suites in YAML, with rules for each test and an optional LLM judge.
- `@agenttrial.agent` and `@agenttrial.tool` decorators for sync and async Python functions.
- A verdict per test: regression, improvement, no change, run more or insufficient data.
- A diff of the path (which tools were called) and of the cost, when the agent records usage.
- The `agenttrial init`, `run` and `report` commands, with a JSON report and exit codes for CI.
- `run` starts each version in a process of its own and can compare two files, folders or
  checkouts.

Needs Python 3.11 or newer. Windows is untested. See the
[README](https://github.com/AnshAggr1303/agenttrial#limitations) for the other limitations.
