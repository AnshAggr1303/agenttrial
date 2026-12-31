"""Acceptance tests for spec 008, rules 6 and 7: Ctrl+C, and output on a real terminal.

They need a process of its own, and signals and terminals of POSIX.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_cli_run import (
    SUITE,
    Cli,
    agent_source,
    isolated,
    last_line,
    lines_of,
    row,
    saved_dir,
)

from agenttrial.runner import load_results

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX")

MAIN = "from agenttrial.cli import app; app(prog_name='agenttrial')"
AGENTS = ("run", "--old", "agents.py:old", "--new", "agents.py:new")
LIMIT = 5  # seconds from Ctrl+C to the end, from the spec

# The test "easy" never ends. It comes after "hard", so that is complete by then.
WAITS = """\
if "easy" in messages[-1]["text"]:
    import asyncio
    Path("waiting.log").open("a").write("waiting\\n")
    await asyncio.sleep(60)
return "good"
"""


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


class Child:
    def __init__(self, cli: Cli, *args: object, **options: Any) -> None:
        self.started = time.monotonic()
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TERM": "xterm-256color"}
        env["PYTHONPATH"] = str(cli.cwd / "fake")
        # -P: like the installed script, without the current directory in sys.path.
        self.process = subprocess.Popen(
            [sys.executable, "-P", "-c", MAIN, *map(str, args)],
            cwd=cli.cwd,
            env=env,
            text=True,
            **{"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, **options},
        )

    def wait_until(self, ready: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 20
        while not ready():
            if self.process.poll() is not None:
                pytest.fail(f"ended early: {self.process.communicate()}")
            assert time.monotonic() < deadline, "nothing happened"
            time.sleep(0.01)

    def interrupt(self) -> None:
        self.process.send_signal(signal.SIGINT)

    def end(self, within: float) -> tuple[str, str]:
        """What it printed, once it ended by itself with exit code 130."""
        began = time.monotonic()
        out, err = self.process.communicate(timeout=30)
        assert time.monotonic() - began < within
        assert self.process.returncode == 130, (out, err)
        assert "Traceback" not in err
        assert "Exception ignored" not in err
        return out, err


@pytest.fixture
def start(cli: Cli) -> Iterator[Callable[..., Child]]:
    children: list[Child] = []

    def start_child(*args: object, **options: Any) -> Child:
        children.append(Child(cli, *args, **options))
        return children[-1]

    yield start_child
    for child in children:
        if child.process.poll() is None:
            child.process.kill()
            child.process.communicate()


Start = Callable[..., Child]


def count(cli: Cli, name: str) -> Callable[[int], Callable[[], bool]]:
    return lambda n: lambda: lines_of(cli.cwd / name) >= n


# Ctrl+C


def check_partial(cli: Cli, out: str) -> dict[str, Any]:
    """The saved results can be read, and `report` shows them the same way."""
    assert "interrupted" in out.lower()
    assert last_line(out).startswith("exit 130:")
    folder = saved_dir(out)
    assert load_results(cli.cwd / folder)
    assert cli("report", folder, code=130).out == out
    report = json.loads((cli.cwd / folder / "report.json").read_text())
    assert (report["interrupted"], report["exit_code"]) == (True, 130)
    return report


def test_interrupt_while_every_agent_waits(cli: Cli, start: Start):
    cli.write("agents.py", agent_source(WAITS, WAITS))
    child = start(*AGENTS, "--json", "report.json")
    child.wait_until(count(cli, "waiting.log")(5))
    time.sleep(0.3)  # the event loop has nothing to do: only a signal handler wakes it
    child.interrupt()
    out, _ = child.end(within=LIMIT)
    report = check_partial(cli, out)
    assert report["stopped_reason"] == "cancelled"
    assert json.loads((cli.cwd / "report.json").read_text()) == report
    assert row(out, "hard").startswith("hard RUN_MORE 6/6 6/6")
    assert row(out, "easy").startswith("easy INSUFFICIENT_DATA 0/0 0/0 n/a")
    assert cli.calls() == 12 + 5  # nothing new was started


def test_interrupt_while_a_sync_agent_blocks(cli: Cli, start: Start):
    waits = WAITS.replace("import asyncio", "import time")
    source = agent_source(waits, waits).replace("await asyncio.sleep(60)", "time.sleep(60)")
    cli.write("agents.py", source.replace("async def", "def"))
    child = start(*AGENTS)
    child.wait_until(count(cli, "waiting.log")(5))
    child.interrupt()
    out, _ = child.end(within=LIMIT)
    check_partial(cli, out)
    assert row(out, "hard").startswith("hard RUN_MORE 6/6 6/6")


@pytest.mark.parametrize("delay", [0, 0.05, 0.3])
def test_interrupt_at_any_moment(delay: float, cli: Cli, start: Start):
    quick = "import asyncio\nawait asyncio.sleep(0.01)\nreturn 'good'"
    cli.write("agents.py", agent_source(quick, quick))
    child = start(*AGENTS, "--runs", 1000)  # would take many seconds
    child.wait_until(lambda: cli.calls() > 0)
    time.sleep(delay)
    child.interrupt()
    out, _ = child.end(within=LIMIT)
    check_partial(cli, out)
    assert cli.calls() < 4000


def test_second_interrupt_ends_at_once(cli: Cli, start: Start):
    stubborn = """\
import asyncio
while True:
    try:
        await asyncio.sleep(60)
    except asyncio.CancelledError:
        Path("refused.log").open("a").write("refused\\n")
"""
    cli.write("agents.py", agent_source(stubborn, stubborn))
    child = start(*AGENTS)
    child.wait_until(lambda: cli.calls() >= 5)
    time.sleep(0.2)
    child.interrupt()
    child.wait_until(count(cli, "refused.log")(1))
    child.interrupt()
    child.end(within=2)  # the runner alone would give the agents 5 seconds


JUDGE = ("--judge", "anthropic:claude-haiku-5-5")
RUBRICS = SUITE.replace("expect:", "judge: Is polite, expect:")


def test_interrupt_of_the_runs_asks_no_judge(cli: Cli, start: Start):
    package = cli.fake_judge()
    cli.write("tests.yaml", RUBRICS)
    cli.write("agents.py", agent_source(WAITS, WAITS))
    child = start(*AGENTS, *JUDGE)
    child.wait_until(count(cli, "waiting.log")(5))
    child.interrupt()
    out, _ = child.end(within=LIMIT)
    report = check_partial(cli, out)
    assert lines_of(package / "judge.log") == 0
    # The runs of "hard" passed their checks, but nobody judged them.
    for side in report["tests"][0]["scores"].values():
        assert (side["passes"], side["fails"], side["errors"]) == (0, 0, 6)


def test_interrupt_of_the_judge(cli: Cli, start: Start):
    package = cli.fake_judge()
    (package / "block").touch()
    cli.write("tests.yaml", RUBRICS)
    # Every run says something else, so each needs an answer of its own.
    unique = "return f'good {agenttrial.current_run().run_index}'"
    failing = "return f'bad {agenttrial.current_run().run_index}'"
    cli.write("agents.py", agent_source(unique, failing))
    child = start(*AGENTS, *JUDGE)
    child.wait_until(count(cli, "fake/judge.log")(5))
    time.sleep(0.2)
    child.interrupt()
    out, _ = child.end(within=LIMIT)
    report = check_partial(cli, out)
    assert lines_of(package / "judge.log") == 5
    for test in report["tests"]:
        old, new = test["scores"]["old"], test["scores"]["new"]
        assert (old["passes"], old["fails"], old["errors"]) == (0, 0, 6)
        # A failed check needs no judge.
        assert (new["passes"], new["fails"], new["errors"]) == (0, 6, 0)


# Terminals


def on_terminal(start: Start, *args: object, stdout: bool, stderr: bool) -> tuple[str, str, int]:
    """Runs the CLI on a pseudoterminal. Returns what that got, the rest of stdout, the code."""
    import fcntl
    import pty
    import struct
    import termios

    ours, theirs = pty.openpty()
    fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 200, 0, 0))
    options = {"stdout": theirs} if stdout else {}
    child = start(*args, **options, **({"stderr": theirs} if stderr else {}))
    os.close(theirs)
    shown = bytearray()

    def read() -> None:
        try:
            while data := os.read(ours, 65536):
                shown.extend(data)
        except OSError:  # how Linux says that the other end is closed
            pass

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    out, err = child.process.communicate(timeout=30)
    reader.join(timeout=10)
    os.close(ours)
    assert "Traceback" not in (err or "") + shown.decode()
    return shown.decode(), out or "", child.process.returncode


def test_progress_only_on_a_terminal(cli: Cli, start: Start):
    cli.write("agents.py", agent_source(new="import asyncio\nawait asyncio.sleep(0.05)\nreturn ''"))
    shown, out, code = on_terminal(start, *AGENTS, stdout=False, stderr=True)
    assert code == 1
    assert shown.strip()
    # The results don't mix with it.
    assert row(out, "hard").startswith("hard REGRESSION")
    assert "\x1b" not in out
    assert "REGRESSION" not in shown

    shown, out, code = on_terminal(start, *AGENTS, "--quiet", stdout=False, stderr=True)
    assert (shown, code) == ("", 1)
    assert row(out, "hard").startswith("hard REGRESSION")

    child = start(*AGENTS)  # not a terminal
    assert child.process.communicate(timeout=30)[1] == ""


def test_label_is_colored_on_a_terminal(cli: Cli, start: Start):
    shown, _, code = on_terminal(start, *AGENTS, "--quiet", stdout=True, stderr=False)
    assert code == 1
    assert re.search(r"\x1b\[[0-9;]*[1-9][0-9;]*m\s*REGRESSION", shown), shown


def test_library_does_not_load_the_cli():
    code = """\
import sys
import agenttrial
print(sorted({"typer", "rich", "click", "agenttrial.cli"} & set(sys.modules)))
import agenttrial.cli
print("typer" in sys.modules)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert done.stdout.split() == ["[]", "True"], done.stderr
