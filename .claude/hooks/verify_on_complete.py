"""Refuses to mark a task complete until every quality gate passes."""

import subprocess
import sys

result = subprocess.run(["./scripts/verify.sh"], capture_output=True, text=True)
if result.returncode != 0:
    print(
        "verify.sh failed, so the task can't be completed yet:\n"
        + result.stdout[-3000:]
        + result.stderr[-2000:],
        file=sys.stderr,
    )
    sys.exit(2)  # exit code 2 blocks completion and sends this feedback
