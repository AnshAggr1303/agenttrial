"""Acceptance tests for ADR-0003: what agents print, answer and know about keys."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from process_helpers import Start, bot, events, mark_root, starting, suite, write_bots
from test_cli_run import Cli, isolated, row

import agenttrial
from agenttrial.runner import RunResults, load_results

AGENTS = ("run", "--old", "agents.py:old", "--new", "agents.py:new")


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


@pytest.fixture
def start(cli: Cli) -> Iterator[Start]:
    yield from starting(cli)


# Every way of printing, and of reading what is not there.
TALK = """\
def talk(side):
    print(f"MARK-{side}-print")
    sys.__stdout__.write(f"MARK-{side}-write\\n")
    os.write(1, f"MARK-{side}-descriptor\\n".encode())
    subprocess.run(["echo", f"MARK-{side}-subprocess"], check=True)


def listen():
    found = [sys.stdin.read(), subprocess.run(["cat"], capture_output=True, text=True).stdout]
    try:
        found.append(input())
    except EOFError:
        found.append("EOF")
    return found


talk("loading")
note("heard", None, found=listen())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs echo and cat")
@pytest.mark.parametrize("args", [("--json", "-"), ()], ids=["json", "table"])
def test_agents_print_to_stderr_and_read_nothing(args: tuple[str, ...], cli: Cli, start: Start):
    cli.write("tests.yaml", suite(6, only="a"))
    body = "talk({!r})\nnote('heard', None, found=listen())\nreturn {!r}"
    bots = [
        bot(side, body.format(side, reply), sync=side == "new")
        for side, reply in (("old", "good"), ("new", "bad"))
    ]
    write_bots(cli, "agents.py", *bots, setup=TALK)
    # An open stdin on which nothing ever arrives, as in a terminal.
    ours, theirs = os.pipe()
    try:
        done = start(*AGENTS, *args, stdin=ours).finish(code=1)
    finally:
        os.close(ours)
        os.close(theirs)
    assert "MARK" not in done.out
    if args:
        assert json.loads(done.out)["exit_code"] == 1  # nothing before or after the report
    else:
        assert row(done.out, "only").startswith("only REGRESSION 6/6 0/6")
    for where, times in (("loading", 2), ("old", 6), ("new", 6)):
        for how in ("print", "write", "descriptor", "subprocess"):
            assert done.err.count(f"MARK-{where}-{how}") == times, (where, how)
    heard = events(cli).of("heard").values("found")
    assert heard == [["", "", "EOF"]] * 14


# What an agent may answer or record. Each is an expression, or a statement.
ODD = {
    "large": "'good ' + 'x' * 5_000_000",
    "large_unicode": "'good \\U0001f600\\u4e16' * 300_000",
    "surrogates": "'good \\ud83d \\udc00 \\ud83d\\ude00'",
    "controls": "'good \\x00 \\x1b[31m \\r\\n \\x7f \\x85 \\ufeff'",
    "separators": "'good \\u2028 \\u2029 \\u200d \\u202e \\u0301'",
    "empty": "''",
    "not_text": "None",
    "echo": "'good ' + text",
    "tool": "tool(card='\\ud83d', amount=10**400, rate=float('nan'), top=float('inf'))",
    "tool_objects": "tool(raw=b'\\xff', when={3, 1}, nested={1: [None, True, 1.0]}, it=object)",
    "tool_name": "tool('evil\\n\\ud83d')",
    "tool_fails": "tool(fail=True)",
    "usage": "use(input_tokens=3, output_tokens=2**60, cost_usd=1e-9)",
    "raises": "1 / 0",
    "raises_surrogate": "[].index('\\ud83d')",
    "raises_own": "fail(Own('a', b=1))",
    "raises_empty": "fail(Own())",
    "cancelled": "fail(asyncio.CancelledError())",
}
TOOLS = """\
class Own(Exception):
    def __init__(self, *args, b=None):
        super().__init__(*args)
        self.args = (self,) if b else args  # can't even be copied


def fail(exc):
    raise exc


def use(**usage):
    agenttrial.record_usage(**usage)
    return "good"


def tool(name="pay", fail=False, **args):
    def pay(**args):
        if fail:
            raise ValueError("\\ud83d declined")
        return {"echo": args, "big": "y" * 200_000}

    try:
        agenttrial.tool(pay, name=name)(**args)
    except ValueError:
        pass
    return "good"
"""
MESSAGE = "\u4e16\u754c \U0001f468\u200d\U0001f469 \u202e abc \u0301 " + "z" * 300_000


def comparable(results: RunResults) -> dict[str, Any]:
    """Everything but ids and times."""
    found: dict[str, Any] = {}
    for test_id, test in results.tests.items():
        for side, runs in (("old", test.old), ("new", test.new)):
            for run in runs:
                data = json.loads(run.to_json())
                del data["id"]
                for turn in data["turns"]:
                    del turn["latency_ms"]
                    for call in turn["tool_calls"]:
                        del call["latency_ms"]
                found[f"{test_id} {side} {run.run_index}"] = data
    return found


def test_conversations_are_those_of_run_suite(cli: Cli):
    """`run_suite`, in one process, shows what they are like today."""
    body = "\n".join(
        f"if text.startswith({name + ':'!r}):\n    return {expression}"
        for name, expression in ODD.items()
    )
    bots = [bot("old", body), bot("new", body, sync=True)]
    write_bots(cli, "agents.py", *bots, setup=TOOLS)
    inputs = {name: f"{name}:{MESSAGE if name == 'echo' else ''}" for name in ODD}
    cli.write("tests.yaml", suite(1, **inputs))
    done = cli(*AGENTS, "--json", "-", "--fail-on", "REGRESSION", code=0)
    ours = comparable(load_results(cli.cwd / json.loads(done.out)["run_dir"]))

    spec = importlib.util.spec_from_file_location("atx_agents", cli.cwd / "agents.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    small = agenttrial.load_suite("tests.yaml")
    results = asyncio.run(
        agenttrial.run_suite(small, old=module.old, new=module.new, runs_dir="library")
    )
    expected = comparable(results)
    assert len(expected) == 2 * len(ODD)
    # One by one: a difference in 5 MB of text would take pytest minutes to explain.
    assert [name for name in expected if ours.get(name) != expected[name]] == []
    assert len(ours) == len(expected)


# Keys

ENV_KEY = "sk-ant-test-FAKE-environment-1234567890"
FILE_KEYS = {"old": "sk-ant-test-FAKE-old-1234567890", "new": "sk-ant-test-FAKE-new-1234567890"}
LATE_KEY = "sk-ant-test-FAKE-running-1234567890"

# Tells its keys wherever it can.
LEAKS = """\
os.environ["ATX_LATE_API_KEY"] = "sk-ant-test-FAKE-" + "running-1234567890"
keys = " ".join(value for name, value in os.environ.items() if name.startswith("ATX_"))
if run == 0:
    # -ww: in full. The process of this version, and the one of the command.
    shown = ["ps", "-ww", "-o", "args=", "-p", f"{os.getpid()},{os.getppid()}"]
    note("ps", None, args=subprocess.run(shown, capture_output=True, text=True).stdout)
agenttrial.tool(lambda **args: {"echo": keys, keys: 1}, name=f"tool {keys}")(card=keys)
if run == 0:
    open(HERE / "missing.txt")  # the error names the path
if run == 1:
    raise RuntimeError(f"refused {keys}")
return f"{run} {keys}"
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs ps")
def test_keys_are_in_nothing_that_we_write(cli: Cli, start: Start):
    folder = f"in {ENV_KEY}"  # so the paths of both checkouts have a key too
    for side, key in FILE_KEYS.items():
        # Set while loading, from a file that only this version has.
        cli.write(f"{folder}/{side}/.env", key)
        mark_root(cli, f"{folder}/{side}")
        setup = "os.environ['ATX_FILE_API_KEY'] = (HERE / '.env').read_text()"
        agent = bot(side, LEAKS, name="bot")
        version = "{os.environ['ATX_FILE_API_KEY']} {os.environ['ATX_API_KEY']}"
        told = agent.replace(f"version='version-{side}'", f'version=f"{side} {version}"')
        assert told != agent
        write_bots(cli, f"{folder}/{side}/agent.py", told, setup=setup, side=side)
    cli.write("tests.yaml", suite(3, only="a"))
    # Not in our own arguments: there the user would have put the key.
    cli.write(
        "agenttrial.yaml", json.dumps({side: f"{folder}/{side}/agent.py:bot" for side in FILE_KEYS})
    )
    args = ("run", "--details", "--json", "report.json", "--fail-on", "REGRESSION")
    done = start(*args, env={"ATX_API_KEY": ENV_KEY}).finish(code=0)
    files = [file for file in (cli.cwd / ".agenttrial").rglob("*") if file.is_file()]
    names = {file.name for file in files}
    assert {"report.json", "results.json", "0.json", "1.json", "2.json"} <= names
    said = {str(file.relative_to(cli.cwd)): file.read_text(encoding="utf-8") for file in files}
    told = [text for where, text in said.items() if where.endswith(("0.json", "2.json"))]
    said |= {"names": "\n".join(map(str, (cli.cwd / ".agenttrial").rglob("*")))}
    said |= {"--json": (cli.cwd / "report.json").read_text(encoding="utf-8")}
    said |= {"stdout": done.out, "stderr": done.err}
    # Shown again by a command that doesn't know the keys.
    [run_dir] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    said |= {"report": cli("report", run_dir, "--details", code=0).out}
    said |= {"report --json": cli("report", run_dir, "--json", "-", code=0).out}
    processes = events(cli).of("ps").values("args")
    assert len(processes) == 2
    for text in processes:
        assert len(text.splitlines()) == 2, "ps should show both processes"
    said |= {f"arguments {number}": text for number, text in enumerate(processes)}
    for key in (ENV_KEY, *FILE_KEYS.values(), LATE_KEY):
        assert [where for where, text in said.items() if key in text] == []
    # The agents did tell them, also in their versions.
    assert ["[redacted]" in text for text in told] == [True] * 4
    versions = json.loads(said["--json"])
    for side in FILE_KEYS:
        assert versions[f"{side}_version"] == f"{side} [redacted] [redacted]"
