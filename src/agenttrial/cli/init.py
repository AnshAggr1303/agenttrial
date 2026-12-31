"""`agenttrial init`: starter files to edit."""

from __future__ import annotations

from pathlib import Path

_SUITE = """\
# What "good" looks like. Each test runs many times on the old and the new agent.
suite: my-agent
defaults:
  runs: 20              # runs per version per test
tests:
  - id: greeting
    input: "Hello!"
    expect:
      reply_contains: ["hello"]        # case-insensitive
      # tools_in_order: [look_up, answer]
      # tools_not_called: [delete]
      # max_tool_calls: 4
      # args:
      #   look_up: {id: 7}
    # judge: "Stays polite"            # graded by an LLM with --judge
"""

_CONFIG = """\
# Settings of `agenttrial run`. Flags override them. Paths are relative to this file.
suite: tests.yaml

# Your agents, each made with @agenttrial.agent(version=...):
# old: agent.py:old
# new: agent.py:new

# runs: 20
# concurrency: 5
# max_cost_usd: 1.0
# run_timeout_s: 120
# judge: anthropic:claude-haiku-5-5
# confidence: 0.95
# margin: 0.2
# fail_on: [REGRESSION]      # also: IMPROVEMENT, NO_CHANGE, RUN_MORE, INSUFFICIENT_DATA
"""


def write_starters() -> list[str]:
    """Create the files that don't exist yet, and say what happened to each."""
    said = []
    for name, text in (("tests.yaml", _SUITE), ("agenttrial.yaml", _CONFIG)):
        try:
            # "x" fails if it exists, so nothing is ever overwritten.
            with Path(name).open("x", encoding="utf-8") as file:
                file.write(text)
            said.append(f"created {name}")
        except FileExistsError:
            said.append(f"kept {name}: it already exists")
    return said
