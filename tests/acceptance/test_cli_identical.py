"""Acceptance tests for the safety net of `agenttrial run`: old and new that behave the same.

Agents in one file can share a module-level setting: each process loads the whole file, and
then a version is compared with itself. A warning says so if, for every test and run number for
which both versions have a valid run, they gave the same replies and called the same tools with
the same arguments.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_cli_run import (
    IDENTICAL,
    SUITE,
    Cli,
    Result,
    agent_source,
    isolated,
    last_line,
    row,
    saved_dir,
    squash,
)


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


def assert_warned(done: Result, expected: bool = True) -> None:
    """Exactly this on stderr, once, and nothing of it on stdout."""
    assert squash(done.err) == (squash(IDENTICAL) if expected else "")
    assert "identically" not in done.out


def check(cli: Cli, expected: bool, *args: object) -> None:
    """The run, its report and `agenttrial report` all say the same."""
    # Few runs are too little data, which fails by default.
    done = cli.run("--json", "report.json", "--fail-on", "REGRESSION", *args, code=0)
    assert_warned(done, expected)
    report = json.loads((cli.cwd / "report.json").read_text(encoding="utf-8"))
    assert report["identical_behavior"] is expected
    again = cli("report", saved_dir(done.out), code=0)
    assert_warned(again, expected)
    assert again.out == done.out


TOP = """\
import asyncio
run = agenttrial.current_run().run_index
easy = "easy" in messages[-1]["text"]
def pay(*amounts, result=None):
    for amount in amounts:
        agenttrial.tool(lambda amount: result, name="pay")(amount=amount)
"""
CRASH = "raise RuntimeError('down')"


def write(cli: Cli, old: str, new: str) -> None:
    cli.write("agents.py", agent_source(TOP + old, TOP + new))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("return 'good'", "return 'good'", id="same reply"),
        pytest.param("return f'good {run}'", "return f'good {run}'", id="varies between runs"),
        pytest.param("return f'good {easy}'", "return f'good {easy}'", id="varies between tests"),
        pytest.param("pay(1, 2)\nreturn 'good'", "pay(1, 2)\nreturn 'good'", id="same calls"),
        pytest.param(
            "pay(1, result='a')\nreturn 'good'", "pay(1, result='b')\nreturn 'good'", id="results"
        ),
        pytest.param(
            "return 'good'",
            "agenttrial.record_usage(cost_usd=0.5, input_tokens=9, output_tokens=9, simulated=True)"
            "\nawait asyncio.sleep(0.02)\nreturn 'good'",
            id="cost, tokens and latency",
        ),
        # Only run 2 is valid in both. What the others said or called doesn't count.
        pytest.param(
            f"if run == 0:\n    {CRASH}\nreturn f'good {{run}}'",
            f"if run == 1:\n    pay(1)\n    {CRASH}\nreturn f'good {{run}}'",
            id="some runs crash",
        ),
        pytest.param(
            "return 'good'", f"if not easy:\n    {CRASH}\nreturn 'good'", id="a test crashes"
        ),
    ],
)
def test_identical_behavior_is_said(old: str, new: str, cli: Cli):
    write(cli, old, new)
    check(cli, True, "--runs", 3)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(
            "return 'good'", "return 'good, too' if not easy else 'good'", id="reply, first test"
        ),
        pytest.param(
            "return 'good'", "return 'good, too' if easy else 'good'", id="reply, last test"
        ),
        pytest.param(
            "return 'good'",
            "return 'good, too' if easy and run == 2 else 'good'",
            id="reply, one run",
        ),
        pytest.param(
            "return f'good {run}'", "return f'good {2 - run}'", id="same replies, other runs"
        ),
        pytest.param("use('a')\nreturn 'good'", "use('b')\nreturn 'good'", id="tool"),
        pytest.param("return 'good'", "use('a')\nreturn 'good'", id="one more tool"),
        pytest.param("use('a')\nreturn 'good'", "use('a', 'a')\nreturn 'good'", id="called twice"),
        pytest.param(
            "use('a', 'b')\nreturn 'good'", "use('b', 'a')\nreturn 'good'", id="order of tools"
        ),
        pytest.param("pay(1)\nreturn 'good'", "pay(2)\nreturn 'good'", id="arguments"),
        pytest.param(
            "pay(1, 2)\nreturn 'good'", "pay(2, 1)\nreturn 'good'", id="order of arguments"
        ),
        pytest.param(CRASH, CRASH, id="both always crash"),
        pytest.param("return 'good'", CRASH, id="new always crashes"),
        pytest.param(
            f"if run != 0:\n    {CRASH}\nreturn 'good'",
            f"if run == 0:\n    {CRASH}\nreturn 'good'",
            id="never valid in the same run",
        ),
    ],
)
def test_no_warning_without_reason(old: str, new: str, cli: Cli):
    write(cli, old, new)
    check(cli, False, "--runs", 3)


def test_timeouts_are_not_compared(cli: Cli):
    slow = "pay(1); await asyncio.sleep(60)"
    write(cli, "return 'good'", f"if run == 0:\n    {slow}\nreturn 'good'")
    check(cli, True, "--runs", 2, "--timeout", 0.3)
    write(cli, slow, slow)
    check(cli, False, "--runs", 1, "--timeout", 0.3)


@pytest.mark.parametrize(
    ("new", "expected"), [("good", True), ("good, too", False)], ids=["identical", "different"]
)
def test_judge_errors_do_not_matter(new: str, expected: bool, cli: Cli):
    cli.write("tests.yaml", SUITE.replace("expect:", "judge: Is polite, expect:"))
    module = cli.fake_judge() / "anthropic.py"
    module.write_text(module.read_text().replace('{"passed": true, "reason": "fine"}', "nonsense"))
    write(cli, "return 'good'", f"return {new!r}")
    check(cli, expected, "--runs", 1, "--judge", "anthropic:claude-haiku-5-5")
    report = json.loads((cli.cwd / "report.json").read_text(encoding="utf-8"))
    assert [test["scores"]["old"]["errors"] for test in report["tests"]] == [1, 1]


@pytest.mark.parametrize(
    "args",
    [["--quiet"], ["--json", "-"], ["--quiet", "--json", "-"], ["--details"]],
    ids=["quiet", "json", "quiet json", "details"],
)
def test_warning_is_on_stderr_whatever_is_printed(args: list[str], cli: Cli):
    write(cli, "return 'good'", "return 'good'")
    done = cli.run(*args, "--fail-on", "RUN_MORE", code=1)
    assert_warned(done)
    [folder] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    again = cli("report", folder, *[arg for arg in args if arg != "--quiet"], code=1)
    assert_warned(again)
    for shown in (done, again):
        if "--json" in args:
            report = json.loads(shown.out)
            assert report["identical_behavior"] is True
            assert report["counts"]["RUN_MORE"] == 2
        else:
            assert row(shown.out, "hard").startswith("hard RUN_MORE 6/6 6/6 0 pts")
            assert last_line(shown.out).startswith("exit 1:")


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "own"])
def test_versions_that_share_a_module_level_setting(shared: bool, cli: Cli):
    cli.write("llm.py", "MODEL = None")
    for version, model in (("v1", "good"), ("v2", "bad")):
        setting = f"llm.MODEL = {model!r}" if shared else f"MODEL = {model!r}"
        cli.write(
            f"{version}.py",
            f"import agenttrial\nimport llm\n{setting}\n"
            f"@agenttrial.agent(version={version!r})\nasync def {version}(messages):\n"
            f"    return {'llm.MODEL' if shared else 'MODEL'}\n",
        )
    cli.write("both.py", "from v1 import v1\nfrom v2 import v2\n")
    done = cli("run", "--old", "both.py:v1", "--new", "both.py:v2", code=0 if shared else 1)
    assert_warned(done, shared)
    # Both use the model that was set last.
    assert row(done.out, "hard").split()[2:4] == (["0/6", "0/6"] if shared else ["6/6", "0/6"])
