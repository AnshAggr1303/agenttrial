"""Blocks edits to tests/acceptance/ (used by the worker agent)."""

import json
import sys

payload = json.load(sys.stdin)
path = str(payload.get("tool_input", {}).get("file_path", ""))
if "tests/acceptance/" in path:
    print(
        "Workers can't edit tests/acceptance/. Message the orchestrator if a test is wrong.",
        file=sys.stderr,
    )
    sys.exit(2)  # exit code 2 blocks the tool call
