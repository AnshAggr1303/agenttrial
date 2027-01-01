"""Acceptance tests for ADR-0003: the command schedules the runs of both versions together."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from process_helpers import HEAD, bot, events, suite, write_bots
from test_cli_run import Cli, isolated

import agenttrial
from agenttrial.runner import load_results

AGENTS = ("--old", "agents.py:old", "--new", "agents.py:new")


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


def test_versions_take_turns(cli: Cli):
    cli.write("tests.yaml", suite(3, second="b", first="a"))
    write_bots(cli, "agents.py", bot("old"), bot("new", "return 'bad'", sync=True))
    cli("run", *AGENTS, "--concurrency", 1)
    expected = [
        (event, test, run, side)
        for test in ("second", "first")  # as in the suite
        for run in range(3)
        for side in ("old", "new")
        for event in ("start", "end")
    ]
    noted = [e for e in events(cli) if e["event"] in ("start", "end")]
    assert [(e["event"], e["test"], e["run"], e["side"]) for e in noted] == expected


# Every run waits until the limit is reached once, so that it must be.
MEET = """\
deadline = time.monotonic() + 20
while seen("start", "old") + seen("start", "new") < 3 and time.monotonic() < deadline:
    {wait}
return "good"
"""


def test_one_concurrency_limit_for_both_versions(cli: Cli):
    cli.write("tests.yaml", suite(8, only="a"))
    old = bot("old", MEET.format(wait="await asyncio.sleep(0.01)"))
    new = bot("new", MEET.format(wait="time.sleep(0.01)"), sync=True)
    write_bots(cli, "agents.py", old, new)
    cli("run", *AGENTS, "--concurrency", 3)
    active = most = 0
    for event in events(cli).values("event"):
        active += {"start": 1, "end": -1}.get(event, 0)
        most = max(most, active)
    assert (most, active) == (3, 0)
    assert len(events(cli).of("end")) == 16


def test_one_budget_for_both_versions(cli: Cli):
    cli.write("tests.yaml", suite(6, first="a", second="b"))
    body = "agenttrial.record_usage(cost_usd=0.01)\nreturn {!r}"
    write_bots(cli, "agents.py", *(bot(side, body.format(side)) for side in ("old", "new")))
    done = cli("run", *AGENTS, "--concurrency", 1, "--max-cost", 0.045, "--json", "-")
    # The fifth run is the one that passes it: old, new, old, new, old.
    assert events(cli).of("start").values("side") == ["old", "new", "old", "new", "old"]
    report = json.loads(done.out)
    assert report["stopped_reason"] == "budget"
    assert report["cost"]["total_usd"] == pytest.approx(0.05)


def test_timeouts_and_a_blocked_event_loop(cli: Cli):
    # Old is sync. New is async, and its first run blocks the event loop of its process until
    # old's healthy runs have ended, and for longer than the timeout.
    old = bot("old", "if run == 0:\n    time.sleep(1.5)\nreturn 'good'", sync=True)
    new = """\
began = time.monotonic()
if run == 0:
    while time.monotonic() < began + 20:
        time.sleep(0.05)
        if seen("end", "old") >= 3 and time.monotonic() > began + 1:
            note("not stalled", "old")
            return "good"
if run == 1:
    await asyncio.sleep(60)
return "bad"
"""
    cli.write("tests.yaml", suite(4, only="a"))
    write_bots(cli, "agents.py", old, bot("new", new))
    done = cli("run", *AGENTS, "--concurrency", 8, "--timeout", 0.6, "--json", "-")
    assert len(events(cli).of("not stalled")) == 1
    runs = load_results(cli.cwd / json.loads(done.out)["run_dir"]).tests["only"]
    said = [
        [run.outcome.error or run.turns[-1].text for run in side] for side in (runs.old, runs.new)
    ]
    late = "TimeoutError"
    assert [text.partition(":")[0] for text in said[0]] == [late, "good", "good", "good"]
    assert [text.partition(":")[0] for text in said[1]] == [late, late, "bad", "bad"]


async def test_run_suite_stays_in_the_callers_process(cli: Cli):
    write_bots(cli, "agents.py")
    module: dict[str, object] = {"__file__": str(cli.cwd / "agents.py")}
    source = HEAD.format(log=str(cli.cwd / "events.log")) + bot("old") + bot("new", sync=True)
    exec(source, module)
    old, new = module["old"], module["new"]
    assert isinstance(old, agenttrial.AgentRun) and isinstance(new, agenttrial.AgentRun)
    cli.write("tests.yaml", suite(2, only="a"))
    await agenttrial.run_suite(agenttrial.load_suite("tests.yaml"), old=old, new=new)
    assert events(cli).of("start").values("pid") == [os.getpid()] * 4
