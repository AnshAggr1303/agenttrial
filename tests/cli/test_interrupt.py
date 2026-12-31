"""The signal setup behind spec 008 rule 6, checked without sending a signal."""

import signal
import sys
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from typer.testing import CliRunner

import agenttrial.cli.run
from agenttrial.cli import app
from agenttrial.cli.versions import Versions

AGENTS = """\
import agenttrial

@agenttrial.agent(version="one")
async def old(messages):
    return "good"

@agenttrial.agent(version="two")
async def new(messages):
    return "good"
"""
SUITE = """\
suite: small
tests:
  - {id: hard, input: hi, runs: 2, expect: {reply_contains: [good]}}
"""


def wakeup_fd() -> int:
    fd = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(fd)
    return fd


@pytest.mark.skipif(sys.platform == "win32", reason="the Windows loop owns its wakeup fd")
def test_a_wakeup_fd_is_set_only_while_the_pipeline_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Without it, a Ctrl+C just before the loop sleeps waits for something else to wake it."""
    (tmp_path / "wakeup_agents.py").write_text(AGENTS)
    (tmp_path / "tests.yaml").write_text(SUITE)
    monkeypatch.chdir(tmp_path)
    seen: dict[str, tuple[int, object]] = {}

    def mine(signum: int, frame: FrameType | None) -> None:
        pass

    def noting(name: str, real: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            seen[name] = wakeup_fd(), signal.getsignal(signal.SIGINT)
            return real(*args, **kwargs)

        return call

    # While the agents load, and once their runs are over.
    monkeypatch.setattr(Versions, "load", noting("load", Versions.load))
    monkeypatch.setattr(agenttrial.cli.run, "decide", noting("decide", agenttrial.cli.run.decide))
    before = signal.signal(signal.SIGINT, mine)
    try:
        agents = ["--old", "wakeup_agents.py:old", "--new", "wakeup_agents.py:new"]
        done = CliRunner().invoke(app, ["run", *agents, "--fail-on", "REGRESSION"])
        assert done.exit_code == 0, done.stderr
        assert set(seen) == {"load", "decide"}
        assert all(fd >= 0 and handler is not mine for fd, handler in seen.values())
        assert signal.getsignal(signal.SIGINT) is mine
        assert signal.set_wakeup_fd(-1) == -1
    finally:
        signal.signal(signal.SIGINT, before)
