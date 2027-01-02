"""Loading may take only so long (ADR-0003), and a closed stdout changes no exit code."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

import agenttrial.cli.versions
from agenttrial.cli import app

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="not tried on Windows")

AGENT = """\
import agenttrial

@agenttrial.agent(version="{side}")
async def bot(messages):
    return "good"
"""
# Ends by itself after a minute, so that a test without the limit fails instead of hanging.
HANG = """\
import subprocess, sys, time
from pathlib import Path

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path(__file__).with_suffix(".pid").write_text(str(child.pid))
for _ in range(60):
    time.sleep(1)
"""
SUITE = """\
suite: small
tests:
  - {id: hard, input: hi, runs: 2, expect: {reply_contains: [good]}}
"""


def gone(pid: int) -> bool:
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def project(folder: Path, hanging: set[str]) -> list[str]:
    (folder / "tests.yaml").write_text(SUITE)
    for side in ("old", "new"):
        code = HANG if side in hanging else AGENT.format(side=side)
        (folder / f"limit_{side}.py").write_text(code)
    return ["run", "--old", "limit_old.py:bot", "--new", "limit_new.py:bot"]


@pytest.mark.parametrize(
    ("hanging", "named"),
    [
        pytest.param({"old"}, "the old version", marks=pytest.mark.slow),
        pytest.param({"new"}, "the new version", marks=pytest.mark.slow),
        ({"old", "new"}, "the old and new versions"),
    ],
)
def test_a_version_that_never_loads_ends_the_command(
    hanging: set[str], named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Long enough for the other version to load, also on a slow machine.
    monkeypatch.setattr(agenttrial.cli.versions, "_LOAD_S", 5)
    monkeypatch.chdir(tmp_path)
    started = time.monotonic()
    done = CliRunner().invoke(app, project(tmp_path, hanging))
    assert time.monotonic() - started < 30
    assert done.exit_code == 2, done.stderr
    errors = [line for line in done.stderr.splitlines() if line.startswith("error:")]
    assert errors == [f"error: loading {named} did not finish within 5 s"]
    assert done.stdout == ""
    assert not (tmp_path / ".agenttrial").exists()
    for side in hanging:  # what the file had started goes too
        assert gone(int((tmp_path / f"limit_{side}.pid").read_text()))


def test_a_closed_stdout_keeps_the_exit_code_of_the_verdict(tmp_path: Path):
    agents = project(tmp_path, set())
    command = [sys.executable, "-c", "from agenttrial.cli import app; app()", *agents]
    done = subprocess.run(
        ["sh", "-c", 'exec "$@" >&-', "sh", *command, "--fail-on", "REGRESSION"],
        cwd=tmp_path,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "error:" not in done.stderr
