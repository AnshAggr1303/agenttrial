"""For the tests of `agenttrial run` with one process per version (ADR-0003).

Agents tell what happens by appending a line to `events.log`: which process they are in,
where, and when a run starts and ends. Tests look at that file and at what the command does,
never at how our processes talk to each other.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Generator
from typing import Any

import pytest
from test_cli_run import Cli, Result

MAIN = "from agenttrial.cli import app; app(prog_name='agenttrial')"
LIMIT = 5  # seconds from the first Ctrl+C to the end

HEAD = """\
import asyncio, json, os, signal, subprocess, sys, time
from pathlib import Path

import agenttrial

HERE = Path(__file__).resolve().parent
LOG = {log!r}


def note(event, side, **more):
    run = agenttrial.current_run()
    where = {{"test": run.test_id, "run": run.run_index}} if run else {{}}
    said = {{"event": event, "side": side, "pid": os.getpid(), "cwd": os.getcwd(), **where, **more}}
    # A single short write, so lines of two processes don't mix. A reader can still see only
    # the first part of it.
    with open(LOG, "a") as log:
        log.write(json.dumps(said) + "\\n")


def seen(event, side):
    # The last line may still be being written.
    lines = map(json.loads, Path(LOG).read_text().split("\\n")[:-1])
    return sum(line["event"] == event and line["side"] == side for line in lines)


def spawn(side):
    # A subprocess that nobody ends. It must not outlive the command.
    code = "import time; time.sleep(300)"
    child = subprocess.Popen([sys.executable, "-I", "-S", "-c", code])
    note("spawned", side, child=child.pid)
"""


class Events(list[dict[str, Any]]):
    def of(self, event: str, side: str | None = None) -> Events:
        return Events(e for e in self if e["event"] == event and side in (None, e["side"]))

    def values(self, key: str) -> list[Any]:
        return [e[key] for e in self]


def events(cli: Cli) -> Events:
    log = cli.cwd / "events.log"
    # The last line may still be being written.
    lines = log.read_text().split("\n")[:-1] if log.exists() else []
    return Events(json.loads(line) for line in lines)


def bot(
    side: str, body: str = "return 'good'", *, name: str | None = None, sync: bool = False
) -> str:
    """An agent that notes when a run starts, and when it ends by returning or raising."""
    inner = textwrap.indent(body, "    ")
    kind, call = ("def", "work") if sync else ("async def", "await work")
    return (
        f"\n@agenttrial.agent(version='version-{side}')\n{kind} {name or side}(messages):\n"
        f"    note('start', {side!r})\n"
        f"    {kind} work(text, run):\n"
        f"{textwrap.indent(inner, '    ')}\n"
        f"    try:\n"
        f"        return {call}(messages[-1]['text'], agenttrial.current_run().run_index)\n"
        f"    finally:\n"
        f"        note('end', {side!r})\n"
    )


def write_bots(
    cli: Cli, file: str, *bots: str, setup: str = "", side: str | None = None, top: str = ""
) -> None:
    """A file with these agents. It notes that it was loaded, and then runs `setup`."""
    head = HEAD.format(log=str(cli.cwd / "events.log"))
    cli.write(file, f"{top}\n{head}\nnote('load', {side!r})\n{setup}\n" + "".join(bots))


def suite(runs: int = 6, **tests: str) -> str:
    """Tests that pass if the reply contains "good". JSON is YAML too."""
    cases = [
        {"id": name, "input": text, "expect": {"reply_contains": ["good"]}}
        for name, text in tests.items()
    ]
    data = {"suite": "small", "defaults": {"runs": runs}, "tests": cases}
    return json.dumps(data, ensure_ascii=False)  # YAML would read an escaped emoji as two


def mark_root(cli: Cli, folder: str, marker: str = ".git/") -> None:
    """`folder` becomes a project root: by a directory (with a slash) or by a file."""
    if marker.endswith("/"):
        (cli.cwd / folder / marker).mkdir(parents=True)
    else:
        cli.write(f"{folder}/{marker}", "")


def assert_no_root_above(cli: Cli) -> None:
    for folder in cli.cwd.parents:
        for marker in (".git", "pyproject.toml"):
            assert not (folder / marker).exists(), f"the tests can't run inside a project: {folder}"


# A command in a process of its own


def alive(pids: set[int]) -> set[int]:
    """Those that still run. A dead one that nobody has waited for yet doesn't."""
    if not pids:
        return set()
    listed = subprocess.run(
        ["ps", "-o", "pid=,stat=", "-p", ",".join(map(str, pids))], capture_output=True, text=True
    ).stdout
    rows = [line.split() for line in listed.splitlines()]
    return {int(pid) for pid, state in rows if not state.startswith("Z")}


def pids_of(cli: Cli) -> set[int]:
    """The processes that the agents ran in, and those they started."""
    noted = events(cli)
    return ({*noted.values("pid"), *noted.of("spawned").values("child")}) - {os.getpid()}


def assert_nothing_left(cli: Cli, *, least: int, within: float = 5) -> None:
    pids = pids_of(cli)
    assert len(pids) >= least, "the agents didn't start what this test is about"
    deadline = time.monotonic() + within
    while left := alive(pids):
        assert time.monotonic() < deadline, f"still running: {left} of {pids}"
        time.sleep(0.05)


class Child:
    """The installed command. What it prints goes to files, so that nothing has to read along."""

    def __init__(self, cli: Cli, *args: object, env: dict[str, str] | None = None, **options: Any):
        self.cli = cli
        ours = {"PYTHONDONTWRITEBYTECODE": "1", "TERM": "xterm-256color"}
        env = {**os.environ, **ours, **(env or {})}
        env.setdefault("PYTHONPATH", str(cli.cwd / "fake"))
        self._files = [cli.cwd / f"{name}.txt" for name in ("stdout", "stderr")]
        with self._files[0].open("wb") as out, self._files[1].open("wb") as err:
            # -P: like the installed script, without the current directory in sys.path.
            self.process = subprocess.Popen(
                [sys.executable, "-P", "-c", MAIN, *map(str, args)],
                cwd=cli.cwd,
                env=env,
                # A group of its own, as in a terminal: tests can interrupt all of it, and a
                # mistake in killing groups doesn't end pytest.
                start_new_session=True,
                **{"stdin": subprocess.DEVNULL, "stdout": out, "stderr": err, **options},
            )

    @property
    def out(self) -> str:
        return self._files[0].read_text(encoding="utf-8")

    @property
    def err(self) -> str:
        return self._files[1].read_text(encoding="utf-8")

    def wait_until(self, ready: Callable[[], bool], within: float = 20) -> None:
        deadline = time.monotonic() + within
        while not ready():
            if self.process.poll() is not None:
                pytest.fail(f"ended early with {self.process.returncode}: {self.out}{self.err}")
            assert time.monotonic() < deadline, f"nothing happened: {self.out}{self.err}"
            time.sleep(0.01)

    def interrupt(self) -> None:
        self.process.send_signal(signal.SIGINT)

    def finish(self, within: float = 30, code: int | None = None) -> Result:
        """What it printed, once it has ended by itself."""
        try:
            self.process.wait(within)
        except subprocess.TimeoutExpired:
            pytest.fail(f"still running after {within} s: {self.out}{self.err}")
        done = Result(self.process.returncode, self.out, self.err)
        assert "Traceback" not in done.err
        assert "Exception ignored" not in done.err
        if code is not None:
            assert done.code == code, done
        return done

    def end(self, within: float = LIMIT) -> tuple[str, str]:
        """The same after Ctrl+C."""
        done = self.finish(within, code=130)
        return done.out, done.err

    def kill(self) -> None:
        """Whatever a test left behind: the command, our processes and those of the agents."""
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        for pid in alive(pids_of(self.cli)):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


Start = Callable[..., Child]


def starting(cli: Cli) -> Generator[Start, None, None]:
    """For a fixture: starts commands in the directory of `cli`, or of another one."""
    children: list[Child] = []

    def start(*args: object, at: Cli | None = None, **options: Any) -> Child:
        children.append(Child(at or cli, *args, **options))
        return children[-1]

    try:
        yield start
    finally:
        for child in children:
            child.kill()
