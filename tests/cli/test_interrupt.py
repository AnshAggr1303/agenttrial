"""The signal setup behind spec 008 rule 6, checked without sending a signal."""

import signal
import sys
from pathlib import Path
from types import FrameType

import pytest
from typer.testing import CliRunner

from agenttrial.cli import app

# Both versions write down whether a wakeup fd is set while the pipeline runs.
AGENTS = """\
import signal
from pathlib import Path

import agenttrial

def note():
    fd = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(fd)
    with Path("fds.log").open("a") as log:
        log.write(f"{fd}\\n")

@agenttrial.agent(version="one")
async def old(messages):
    note()
    return "good"

@agenttrial.agent(version="two")
async def new(messages):
    note()
    return "good"
"""
SUITE = """\
suite: small
tests:
  - {id: hard, input: hi, runs: 2, expect: {reply_contains: [good]}}
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the Windows loop owns its wakeup fd")
def test_a_wakeup_fd_is_set_only_while_the_pipeline_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Without it, a Ctrl+C just before the loop sleeps waits for something else to wake it."""
    (tmp_path / "wakeup_agents.py").write_text(AGENTS)
    (tmp_path / "tests.yaml").write_text(SUITE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))

    def mine(signum: int, frame: FrameType | None) -> None:
        pass

    before = signal.signal(signal.SIGINT, mine)
    try:
        agents = ["--old", "wakeup_agents.py:old", "--new", "wakeup_agents.py:new"]
        done = CliRunner().invoke(app, ["run", *agents, "--fail-on", "REGRESSION"])
        assert done.exit_code == 0, done.stderr
        seen = [int(line) for line in (tmp_path / "fds.log").read_text().split()]
        assert len(seen) == 4
        assert all(fd >= 0 for fd in seen)
        assert signal.getsignal(signal.SIGINT) is mine
        left = signal.set_wakeup_fd(-1)
        assert left == -1
    finally:
        signal.signal(signal.SIGINT, before)
