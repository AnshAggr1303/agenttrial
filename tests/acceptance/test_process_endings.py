"""Acceptance tests for ADR-0003: how a command ends, and that no process outlives it.

By a version's process that dies, by Ctrl+C, by being killed, and normally.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from process_helpers import (
    LIMIT,
    Child,
    Start,
    assert_nothing_left,
    bot,
    events,
    starting,
    suite,
    write_bots,
)
from test_cli_run import Cli, isolated, last_line, row, saved_dir

from agenttrial import Conversation
from agenttrial.runner import load_results

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs signals and ps")

AGENTS = ("run", "--old", "agents.py:old", "--new", "agents.py:new")
KEY = "sk-ant-test-FAKE-crash-1234567890"


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


@pytest.fixture
def start(cli: Cli) -> Iterator[Start]:
    yield from starting(cli)


def assert_blames(err: str, side: str, how: str) -> None:
    """One message that says which version's process ended, and how."""
    [line] = [line for line in err.splitlines() if line.startswith("error:")]
    other = {"old": "new", "new": "old"}[side]
    assert re.search(rf"\b{side}\b", line), line
    assert not re.search(rf"\b{other}\b", line), line
    assert re.search(how, line), line


@pytest.mark.parametrize(
    ("side", "ends", "how"),
    [
        ("new", "os._exit(3)", r"\b3\b"),
        ("old", "os._exit(0)", r"\b0\b"),  # it says it is fine, but the runs are missing
        ("old", "os.kill(os.getpid(), signal.SIGKILL)", r"SIGKILL|signal 9\b"),
        ("new", "os.kill(os.getpid(), signal.SIGSEGV)", r"SIGSEGV|signal 11\b"),
        ("new", "raise SystemExit('bye ' + os.environ['ATX_API_KEY'])", "SystemExit"),
    ],
    ids=["exit 3", "exit 0", "killed", "segfault", "SystemExit"],
)
def test_process_that_dies_during_a_run(side: str, ends: str, how: str, cli: Cli, start: Start):
    cli.write("tests.yaml", suite(6, first="a", second="b"))
    crash = f"if text == 'b' and run == 2:\n    {ends}\nreturn 'good'"
    bots = [bot(one, crash if one == side else "return 'good'") for one in ("old", "new")]
    write_bots(cli, "agents.py", *bots, setup="spawn(None)")
    done = start(*AGENTS, "--concurrency", 1, "--json", "report.json", env={"ATX_API_KEY": KEY})
    # Never 1, which would look like a regression.
    shown = done.finish(code=2)
    assert shown.out.strip() == ""
    assert_blames(shown.err, side, how)
    assert KEY not in shown.err
    # What was finished before is saved, but there is no result.
    [folder] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    saved = [Conversation.from_json(file.read_text("utf-8")) for file in folder.rglob("*.json")]
    assert len(saved) == 12 + 4 + (side == "new")
    assert not [run for run in saved if run.errored]
    assert not (cli.cwd / "report.json").exists()
    assert_nothing_left(cli, least=4)


@pytest.mark.parametrize(
    ("fails", "how"),
    [("os._exit(1)", r"\b1\b"), ("raise RuntimeError('no database')", "RuntimeError: no database")],
    ids=["dies", "raises"],
)
def test_version_that_cannot_be_loaded(fails: str, how: str, cli: Cli, start: Start):
    write_bots(cli, "old.py", bot("old"), setup="spawn('old')", side="old")
    # Once old is there, so that something could be left.
    waits = "while not seen('spawned', 'old'):\n    time.sleep(0.01)\nspawn('new')\n"
    write_bots(cli, "new.py", bot("new"), setup=waits + fails, side="new")
    done = start("run", "--old", "old.py:old", "--new", "new.py:new").finish(code=2)
    assert done.out.strip() == ""
    if "exit" in fails:
        assert_blames(done.err, "new", how)
    assert re.search(how, done.err)
    assert not events(cli).of("start")
    assert_nothing_left(cli, least=4)


def test_nothing_is_left_after_a_normal_end(cli: Cli, start: Start):
    cli.write("tests.yaml", suite(6, only="a"))
    # An exit hook, say of a tracing library, still runs.
    setup = "import atexit\natexit.register(note, 'hook', None)\nspawn(None)"
    bots = [bot("old", "spawn('old')\nreturn 'good'"), bot("new", "return 'bad'", sync=True)]
    write_bots(cli, "agents.py", *bots, setup=setup)
    start(*AGENTS).finish(code=1)
    assert len(set(events(cli).of("hook").values("pid"))) == 2
    assert_nothing_left(cli, least=2 + 2 + 6)


def test_nothing_is_left_when_the_command_is_killed(cli: Cli, start: Start):
    cli.write("tests.yaml", suite(6, only="a"))
    # One blocks its event loop and the other its threads.
    waits = "while True:\n    time.sleep(0.1)"
    bots = [bot("old", waits), bot("new", waits, sync=True)]
    write_bots(cli, "agents.py", *bots, setup="spawn(None)")
    child = start(*AGENTS)
    child.wait_until(lambda: {*events(cli).of("start").values("side")} == {"old", "new"})
    child.process.send_signal(signal.SIGKILL)
    child.process.wait(10)
    assert_nothing_left(cli, least=4, within=10)


# Ctrl+C

SUITE = suite(6, first="a", second="b")  # the runs of "first" end, those of "second" wait
IGNORES = """\
while True:
    try:
        await asyncio.sleep(60)
    except asyncio.CancelledError:
        note("refused", None)
"""
BLOCKS = "while True:\n    time.sleep(0.05)"


def waiting(body: str, sync: bool = False) -> str:
    """Runs of "first" end. Those of "second" note that they wait, and then do `body`."""
    # Not before every run of "first" has been handed over: blocking could hold that up.
    pause = "time.sleep" if sync else "await asyncio.sleep"
    return f"""\
if text == "a":
    return "good"
while seen("end", "old") + seen("end", "new") < 12:
    {pause}(0.01)
{pause}(0.3)
note("waiting", None)
{body}"""


def check_partial(cli: Cli, out: str) -> None:
    """What had ended is reported and saved, and nothing counts as a crash."""
    assert "interrupted" in out.lower()
    assert last_line(out).startswith("exit 130:")
    assert row(out, "first").startswith("first RUN_MORE 6/6 6/6")
    assert row(out, "second").startswith("second INSUFFICIENT_DATA 0/0 0/0")
    assert "errors in" not in out
    folder = cli.cwd / saved_dir(out)
    assert load_results(folder).stopped_reason == "cancelled"
    assert json.loads((folder / "report.json").read_text(encoding="utf-8"))["interrupted"] is True


def test_stubborn_agents_end_in_time(cli: Cli, start: Start, monkeypatch: pytest.MonkeyPatch):
    """Four commands at once, as each may take nearly 5 seconds."""
    kinds = {
        "ignores being cancelled": (waiting(IGNORES), False, ""),
        "blocks the event loop": (waiting(BLOCKS), False, ""),
        "sits in a thread": (waiting(BLOCKS, sync=True), True, ""),
        "still loads": ("", False, "note('waiting', None)\ntime.sleep(300)"),
    }
    commands = {}
    for name, (body, sync, setup) in kinds.items():
        (cli.cwd / name).mkdir()
        here = Cli(cli.cwd / name, monkeypatch)
        here.write("tests.yaml", SUITE)
        bots = [bot(side, body or "pass", sync=sync) for side in ("old", "new")]
        write_bots(here, "agents.py", *bots, setup=f"spawn(None)\n{setup}")
        commands[name] = start(*AGENTS, at=here)
    for child in commands.values():
        # In both processes, so that each has something that won't end.
        child.wait_until(
            lambda child=child: len(set(events(child.cli).of("waiting").values("pid"))) == 2
        )
    pressed, took = {}, {}
    for name, child in commands.items():
        pressed[name] = time.monotonic()
        child.interrupt()
    while len(took) < len(commands) and time.monotonic() < pressed["still loads"] + 20:
        for name, child in commands.items():
            if name not in took and child.process.poll() is not None:
                took[name] = time.monotonic() - pressed[name]
        time.sleep(0.01)
    assert {name: took.get(name, 99) for name in kinds if took.get(name, 99) >= LIMIT} == {}
    for name, child in commands.items():
        out, _ = child.end(1)
        if name != "still loads":
            check_partial(child.cli, out)
        assert_nothing_left(child.cli, least=4)


def test_terminal_ctrl_c_lets_agents_clean_up(cli: Cli, start: Start):
    """A terminal sends Ctrl+C to the whole process group of the command."""
    # A subprocess that got the signal too would make the agent fail.
    body = """\
child = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(300)")
note("spawned", None, child=child.pid)
try:
    if await child.wait():
        raise RuntimeError("the subprocess was interrupted")
finally:
    child.kill()
    await asyncio.sleep(1)
    note("cleaned up", None)
"""
    cli.write("tests.yaml", SUITE)
    write_bots(cli, "agents.py", *(bot(side, waiting(body)) for side in ("old", "new")))
    child = start(*AGENTS, "--concurrency", 4)
    child.wait_until(lambda: len(events(cli).of("spawned")) == 4)
    os.killpg(child.process.pid, signal.SIGINT)
    out, _ = child.end(within=LIMIT)
    check_partial(cli, out)
    assert len(events(cli).of("cleaned up")) == 4
    assert len(events(cli).of("start")) == 12 + 4  # nothing new was started
    assert_nothing_left(cli, least=2 + 4)


def test_second_ctrl_c_leaves_nothing(cli: Cli, start: Start):
    cli.write("tests.yaml", SUITE)
    bots = bot("old", waiting(IGNORES)), bot("new", waiting(BLOCKS))
    write_bots(cli, "agents.py", *bots, setup="spawn(None)")
    child = start(*AGENTS)
    child.wait_until(lambda: len(set(events(cli).of("waiting").values("pid"))) == 2)
    os.killpg(child.process.pid, signal.SIGINT)
    child.wait_until(lambda: len(events(cli).of("refused")) > 0)
    os.killpg(child.process.pid, signal.SIGINT)
    child.end(within=2)  # the first alone would give the agents 4 seconds
    assert_nothing_left(cli, least=4)


# Two commands that take long. They are started first and checked last, so that the
# tests above run in the meantime.


@pytest.fixture(scope="module", autouse=True)
def slow(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Child]]:
    patch = pytest.MonkeyPatch()
    folder = tmp_path_factory.mktemp("slow").resolve()
    starts = starting(Cli(folder, patch))
    start_child = next(starts)
    commands = {}
    # The first run of new never comes back, and nothing can interrupt it.
    waits = "if run == 0:\n    while True:\n        time.sleep(0.1)\nreturn 'bad'"
    for name, sync in (("hung", False), ("stuck thread", True)):
        (folder / name).mkdir()
        here = Cli(folder / name, patch)
        here.write("tests.yaml", suite(6, only="a"))
        bots = bot("old"), bot("new", waits, sync=sync)
        write_bots(here, "agents.py", *bots, setup="spawn(None)")
        commands[name] = start_child(*AGENTS, "--timeout", 0.5, at=here)
    yield commands
    starts.close()
    patch.undo()


def test_stuck_thread_does_not_keep_the_command(slow: dict[str, Child]):
    child = slow["stuck thread"]
    done = child.finish(20, code=1)
    assert "errors in only: new 1" in done.out
    assert_nothing_left(child.cli, least=4)


def test_hung_version_is_killed(slow: dict[str, Child]):
    # 10 seconds after the run's timeout.
    child = slow["hung"]
    done = child.finish(25, code=2)
    assert done.out.strip() == ""
    assert_blames(done.err, "new", r"(?i)respon|hung|hang|killed|block")
    assert_nothing_left(child.cli, least=4)
    assert not list(child.cli.cwd.rglob("report.json"))
