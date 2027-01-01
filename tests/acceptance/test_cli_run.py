"""Acceptance tests for spec 008: `agenttrial run`, its table, footer and exit codes.

The other test files of the CLI import `Cli` and `isolated` from here. The command runs in this
process with Typer's CliRunner, and starts its two processes for small agents that are written
to a temporary directory. What agents print is not in `Result`: it goes to the real stderr.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import re
import sys
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import agenttrial
from agenttrial.runner import load_results

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples" / "payease"

# "hard" gets worse in the new version, "easy" stays the same. Not in alphabetical order.
SUITE = """\
suite: small
defaults: {runs: 6}
tests:
  - {id: hard, input: a hard question, expect: {reply_contains: [good]}}
  - {id: easy, input: an easy question, expect: {reply_contains: [good]}}
"""

HEAD = '''\
from pathlib import Path

import agenttrial


def called():
    with Path(__file__).with_name("calls.log").open("a") as log:
        log.write("called\\n")


def use(*names):
    """Calls a tool of each name."""
    for name in names:
        agenttrial.tool(lambda: None, name=name)()

'''
OLD = """\
use("check", "pay")
agenttrial.record_usage(cost_usd=0.02)
return "good"
"""
NEW = """\
easy = "easy" in messages[-1]["text"]
use(*(["check", "pay"] if easy else ["pay"]))
agenttrial.record_usage(cost_usd=0.01)
return "good" if easy else "bad"
"""

BAD = "return 'bad'"

FAKE_ANTHROPIC = """\
import asyncio
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent


class AsyncAnthropic:
    def __init__(self, **_):
        self.messages = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def create(self, **_):
        with (HERE / "judge.log").open("a") as log:
            log.write("called\\n")
        if (HERE / "block").exists():
            await asyncio.sleep(60)
        text = '{"passed": true, "reason": "fine"}'
        part = SimpleNamespace(type="text", text=text)
        return SimpleNamespace(stop_reason="end_turn", content=[part])
"""

IDENTICAL = (
    "warning: old and new behaved identically in every run. Check they really differ "
    "(shared settings or imports?)"
)

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_BOX = re.compile("[\u2500-\u257f|]")


@dataclass
class Result:
    code: int
    out: str
    err: str


def plain(text: str) -> str:
    return _ANSI.sub("", text)


def squash(text: str) -> str:
    """For looking up words in an error message, which may be wrapped in a box."""
    return re.sub(r"\s", "", _BOX.sub("", plain(text))).lower()


def agent_source(old: str = OLD, new: str = NEW, versions: tuple[str, str] = ("one", "two")) -> str:
    source = HEAD
    for name, body, version in zip(("old", "new"), (old, new), versions, strict=True):
        source += f"\n@agenttrial.agent(version={version!r})\nasync def {name}(messages):\n"
        source += textwrap.indent(f"called()\n{body}", "    ") + "\n"
    return source


def lines_of(path: Path) -> int:
    return len(path.read_text().splitlines()) if path.exists() else 0


class Cli:
    """Calls the CLI in a directory with agents.py and tests.yaml."""

    def __init__(self, cwd: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cwd = cwd
        self._monkeypatch = monkeypatch
        self.write("agents.py", agent_source())
        self.write("tests.yaml", SUITE)

    def __call__(self, *args: object, code: int | None = None) -> Result:
        from typer.testing import CliRunner

        # isort: split
        # On its own, because ruff sorts it differently before the module exists.
        from agenttrial.cli import app

        importlib.invalidate_caches()
        done = CliRunner().invoke(app, [str(arg) for arg in args])
        if done.exception is not None and not isinstance(done.exception, SystemExit):
            raise AssertionError("the CLI let an exception out") from done.exception
        result = Result(done.exit_code, done.stdout, done.stderr)
        assert "Traceback" not in result.out + result.err
        if code is not None:
            assert result.code == code, result
        return result

    def run(self, *args: object, code: int | None = None) -> Result:
        return self("run", "--old", "agents.py:old", "--new", "agents.py:new", *args, code=code)

    def report(self, *args: object) -> dict[str, Any]:
        """`run`, as JSON."""
        done = self.run(*args, "--json", "-")
        assert done.code in (0, 1), done
        return json.loads(done.out)

    def refused(self, *args: object, says: tuple[str, ...] = ()) -> Result:
        """Exit 2 with these words on stderr, before any agent was called."""
        done = self(*args, code=2)
        assert done.out.strip() == ""
        assert done.err.strip()
        for words in says:
            assert squash(words) in squash(done.err), done.err
        assert self.calls() == 0
        return done

    def write(self, name: str, text: str) -> Path:
        path = self.cwd / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def calls(self) -> int:
        """How often an agent was called."""
        return sum(lines_of(log) for log in self.cwd.rglob("calls.log"))

    def fake_judge(self) -> Path:
        """Installs a fake anthropic package. Returns its directory."""
        package = self.write("fake/anthropic.py", FAKE_ANTHROPIC).parent
        self._monkeypatch.delitem(sys.modules, "anthropic", raising=False)
        self._monkeypatch.syspath_prepend(str(package))
        self._monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-FAKE-1234567890")
        return package


def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    """A `Cli` in a directory of its own, which leaves nothing in sys.modules or sys.path."""
    tmp_path = tmp_path.resolve()  # a symlink on macOS

    def forget_modules() -> None:
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if isinstance(file, str) and file.startswith(f"{tmp_path}{os.sep}"):
                del sys.modules[name]
        # Their names are common, and other tests import them too.
        for file in DEMO.glob("*.py"):
            sys.modules.pop(file.stem, None)

    for name in ("FORCE_COLOR", "NO_COLOR", "PY_COLORS", "TTY_COMPATIBLE", "COLUMNS"):
        monkeypatch.delenv(name, raising=False)
    for name in ("PAYEASE_BRAIN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes the import fail
    # A rewritten file could otherwise be mistaken for its cached version.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")  # in the processes of the agents
    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    path = list(sys.path)
    forget_modules()
    yield Cli(cwd, monkeypatch)
    sys.path[:] = path
    forget_modules()


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


def row(out: str, test_id: str) -> str:
    """The table's line for this test, with single spaces."""
    lines = [" ".join(_BOX.sub(" ", line).split()) for line in out.splitlines()]
    [found] = [line for line in lines if line.startswith(f"{test_id} ")]
    return found


def saved_dir(out: str) -> str:
    [found] = re.findall(r"saved to (.+)", out)
    return found.strip()


def last_line(out: str) -> str:
    return out.rstrip().splitlines()[-1].strip()


# The table


def test_table(cli: Cli):
    done = cli.run(code=1)
    lines = [" ".join(_BOX.sub(" ", line).split()) for line in done.out.splitlines()]
    assert "test verdict old new change (95% CI) path cost" in lines
    hard, easy = row(done.out, "hard"), row(done.out, "easy")
    assert re.fullmatch(
        r"hard REGRESSION 6/6 0/6 -100 pts \(-100, -\d+\) skipped check -50%", hard
    ), hard
    assert re.fullmatch(r"easy RUN_MORE 6/6 6/6 0 pts \(-39, \+39\) same path -50%", easy), easy
    assert lines.index(hard) < lines.index(easy)  # as in the suite
    assert done.err == ""


def test_change_is_the_one_of_the_verdict(cli: Cli):
    # 6 of 9 instead of 9 of 9: numbers that aren't symmetric.
    cli.write("agents.py", agent_source(new="return 'bad' if index() % 3 == 0 else 'good'"))
    with (cli.cwd / "agents.py").open("a") as file:
        file.write("\ndef index():\n    return agenttrial.current_run().run_index\n")
    done = cli.run("--runs", 9, "--confidence", 0.9, "--json", "report.json")
    assert "change (90% CI)" in done.out
    verdict = json.loads((cli.cwd / "report.json").read_text())["tests"][0]["verdict"]
    found = re.search(r"([+-]\d+) pts \(([+-]\d+), ([+-]\d+)\)", row(done.out, "hard"))
    assert found, done.out
    for shown, name in zip(found.groups(), ("diff", "ci_low", "ci_high"), strict=True):
        assert int(shown) == pytest.approx(verdict[name] * 100, abs=0.51)
    assert found[1] == "-33"


def test_confidence_in_the_header_is_not_rounded(cli: Cli):
    assert "change (99.9% CI)" in cli.run("--confidence", 0.999).out


def test_nothing_to_compare_is_not_a_number(cli: Cli):
    cli.write("agents.py", agent_source(new="raise RuntimeError('down')"))
    done = cli.run(code=1)
    assert row(done.out, "hard") == "hard INSUFFICIENT_DATA 6/6 0/0 n/a no valid runs in new n/a"


def test_errors_are_shown_only_if_there_are_any(cli: Cli):
    assert "error" not in cli.run().out.lower()
    crash = "if agenttrial.current_run().run_index < 2:\n    raise RuntimeError('down')\n"
    cli.write("agents.py", agent_source(new=crash + NEW))
    done = cli.run("--runs", 9)
    assert " 9/9 0/7 " in row(done.out, "hard")
    said = [line for line in done.out.lower().splitlines() if "error" in line]
    assert any("new" in line and re.search(r"\b2\b", line) for line in said), done.out


@pytest.mark.parametrize("columns", [None, "40"], ids=["default", "COLUMNS=40"])
def test_long_rows_are_not_wrapped_or_cut(
    columns: str | None, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    if columns:
        monkeypatch.setenv("COLUMNS", columns)
    test_id, tool = (
        "a_test_with_a_name_of_forty_characters__",
        "check_the_status_of_a_transaction_first",
    )
    cli.write("tests.yaml", SUITE.replace("hard,", f"{test_id},", 1))
    cli.write("agents.py", agent_source(f"use({tool!r})\nreturn 'good'", BAD))
    done = cli.run(code=1)
    line = row(done.out, test_id)
    assert line.startswith(f"{test_id} REGRESSION 6/6 0/6 -100 pts (")
    assert f"skipped {tool}" in line
    assert "\x1b" not in done.out


# The footer


def test_footer(cli: Cli):
    done = cli.run(code=1)
    assert re.search(r"\b1 regression\b", done.out)
    assert re.search(r"\b1 run more\b", done.out)
    for label in ("improvement", "no change", "insufficient data"):
        assert label not in done.out.lower()
    # 12 runs of $0.02 and 12 of $0.01.
    [cost] = re.findall(r"total cost \$(\d+\.\d+)", done.out)
    assert float(cost) == pytest.approx(0.36, abs=0.0051)
    assert "simulated" not in done.out
    assert last_line(done.out).startswith("exit 1:")
    assert "REGRESSION" in last_line(done.out)
    # For people who didn't ask for them, no notes about things that didn't happen.
    for word in ("budget", "judge", "interrupted"):
        assert word not in done.out.lower()


@pytest.mark.parametrize(
    ("old", "new", "marked"),
    [
        ("cost_usd=0.02, simulated=True", "cost_usd=0.01, simulated=True", "(simulated)"),
        ("cost_usd=0.02, simulated=True", "cost_usd=0.01", "(partly simulated)"),
        ("cost_usd=0.02, simulated=True", "input_tokens=5", "(simulated)"),
        ("cost_usd=0.02", "input_tokens=5, simulated=True", None),
    ],
    ids=["all", "some", "all that have a cost", "tokens only"],
)
def test_simulated_cost_is_marked(old: str, new: str, marked: str | None, cli: Cli):
    body = "agenttrial.record_usage({})\nreturn 'good'"
    cli.write("agents.py", agent_source(body.format(old), body.format(new)))
    done = cli.run(code=0)
    [cost_line] = [line for line in done.out.splitlines() if "total cost $" in line]
    if marked:
        assert re.search(r"total cost \$[\d.]+ " + re.escape(marked), cost_line)
    else:
        assert "simulated" not in done.out


def test_results_are_saved(cli: Cli):
    folder = saved_dir(cli.run().out)
    assert (cli.cwd / folder).parent == cli.cwd / ".agenttrial" / "runs"
    assert len(load_results(folder).tests["hard"].old) == 6
    folder = saved_dir(cli.run("--out-dir", "elsewhere/runs").out)
    assert (cli.cwd / folder).parent == cli.cwd / "elsewhere" / "runs"


def test_budget_stop_is_said(cli: Cli):
    done = cli.run("--max-cost", 0.05, "--concurrency", 1, code=1)
    assert cli.calls() < 24
    assert "budget" in done.out.lower()
    assert row(done.out, "easy").startswith("easy INSUFFICIENT_DATA 0/0 0/0 n/a")


def test_unchecked_rubrics_are_said(cli: Cli):
    cli.write("tests.yaml", SUITE.replace("id: hard,", "id: hard, judge: Is polite,"))
    assert "judge" in cli.run(code=1).out.lower()
    cli.fake_judge()
    assert "judge" not in cli.run("--judge", "anthropic:claude-haiku-5-5", code=1).out.lower()
    # A blank rubric is none.
    cli.write("tests.yaml", SUITE.replace("id: hard,", "id: hard, judge: ' ',"))
    assert "judge" not in cli.run(code=1).out.lower()


# --details


def test_details(cli: Cli):
    tools = [f"tool_{letter}" for letter in "abcde"]
    cli.write("agents.py", agent_source("return 'good'", f"use(*{tools})\nreturn 'bad'"))
    short = cli.run("--json", "report.json", code=1)
    assert not re.search(r"\+\d+ more", short.out)
    assert "pass^" not in short.out

    done = cli.run("--details", code=1)
    test = json.loads((cli.cwd / "report.json").read_text())["tests"][0]
    notable = test["path"]["notable"]
    assert len(notable) == 6
    text = " ".join(done.out.split())
    # The most important three, for each of the two tests.
    assert [text.count(line) for line in notable] == [2, 2, 2, 0, 0, 0]
    assert text.count("+3 more") == 2
    assert test["verdict"]["reason"] in text
    assert test["verdict"]["reason"] not in " ".join(short.out.split())
    assert "pass^5" in text


def test_details_of_three_lines_need_no_summary(cli: Cli):
    # Two tools, and the average number of calls.
    cli.write("agents.py", agent_source("return 'good'", "use('a', 'b')\nreturn 'bad'"))
    done = cli.run("--details", code=1)
    assert done.out.count("average tool calls") == 2
    assert not re.search(r"\+\d+ more", done.out)


# Exit codes


@pytest.mark.parametrize(
    ("args", "code"),
    [
        ([], 1),
        (["--fail-on", "RUN_MORE"], 1),
        (["--fail-on", "INSUFFICIENT_DATA"], 0),  # it replaces the default
        (["--fail-on", "INSUFFICIENT_DATA", "--fail-on", "REGRESSION"], 1),
        (["--runs", "3"], 1),  # INSUFFICIENT_DATA, which is in the default
        (["--runs", "3", "--fail-on", "REGRESSION"], 0),
        (["--runs", "3", "--fail-on", "INSUFFICIENT_DATA"], 1),
        (["--fail-on", "IMPROVEMENT"], 0),
    ],
)
def test_exit_code_follows_fail_on(args: list[str], code: int, cli: Cli):
    done = cli.run(*args, code=code)
    assert last_line(done.out).startswith(f"exit {code}:")


@pytest.mark.parametrize(
    ("old", "new", "runs", "label", "code"),
    [
        ("return 'good'", BAD, 6, "REGRESSION", 1),
        ("return 'good'", "return 'good'", 3, "INSUFFICIENT_DATA", 1),
        ("return 'good'", "raise RuntimeError('down')", 6, "INSUFFICIENT_DATA", 1),
        ("return 'good'", "return 'good'", 6, "RUN_MORE", 0),
        ("return 'good'", "return 'good'", 20, "NO_CHANGE", 0),
        (BAD, "return 'good'", 6, "IMPROVEMENT", 0),
    ],
    ids=["worse", "few runs", "new always crashes", "run more", "no change", "better"],
)
def test_labels_that_fail_by_default(
    old: str, new: str, runs: int, label: str, code: int, cli: Cli
):
    cli.write("agents.py", agent_source(old, new))
    done = cli.run("--runs", runs, "--json", "report.json", code=code)
    report = json.loads((cli.cwd / "report.json").read_text(encoding="utf-8"))
    assert {name for name, count in report["counts"].items() if count} == {label}
    assert report["settings"]["fail_on"] == ["REGRESSION", "INSUFFICIENT_DATA"]
    assert report["exit_code"] == code
    if code:
        assert last_line(done.out) == f"exit 1: {label} found"
    assert last_line(cli("report", saved_dir(done.out), code=code).out) == last_line(done.out)


def test_improvement_is_not_a_failure(cli: Cli):
    swapped = ["run", "--old", "agents.py:new", "--new", "agents.py:old"]
    assert row(cli(*swapped, code=0).out, "hard").startswith("hard IMPROVEMENT 0/6 6/6 +100 pts (+")
    cli(*swapped, "--fail-on", "IMPROVEMENT", code=1)


@pytest.mark.parametrize("args", [["--nope"], ["--json"], ["extra"]])
def test_usage_errors(args: list[str], cli: Cli):
    cli.refused("run", "--old", "agents.py:old", "--new", "agents.py:new", *args)


def test_failure_of_agenttrial_itself_is_not_a_regression(cli: Cli):
    cli.write("taken", "a file")
    cli.refused(
        "run", "--old", "agents.py:old", "--new", "agents.py:new", "--out-dir", "taken/runs"
    )
    # The report can't be written: only found out after the runs, but still not 1.
    done = cli.run("--json", ".", code=2)
    assert done.err.strip()
    # The runs were paid for, so their report is in the run directory.
    [folder] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    assert row(cli("report", folder, code=1).out, "hard").startswith("hard REGRESSION")


# Escaping


@pytest.mark.parametrize("details", [[], ["--details"]], ids=["table", "details"])
def test_control_characters_cannot_break_a_row(details: list[str], cli: Cli):
    name = "evil\n\r\t\x07\x85\u2028\x1b[45;5m\x1b]0;owned\x07end"
    cli.write("agents.py", agent_source(f"use({name!r})\nreturn 'good'", BAD))
    done = cli.run(*details, code=1)
    line = row(done.out, "hard")
    assert line.index("skipped evil") < line.index("end")
    assert not set("\r\t\x07\x85\u2028\x1b") & set(done.out)
    assert not [line for line in done.out.splitlines() if line.strip().startswith("end")]


def test_markup_is_shown_as_it_is(cli: Cli):
    # Each test of the suite uses the tool that it is about.
    names = ["[red]pay[/red]", "[/]", "[link=http://x]a", ":smile:", "{x}%s"]
    tests = "".join(
        f"  - {{id: test{number}, input: '{number}', expect: {{reply_contains: [good]}}}}\n"
        for number in range(len(names))
    )
    cli.write("tests.yaml", f"suite: small\ndefaults: {{runs: 6}}\ntests:\n{tests}")
    old = f"use({names}[int(messages[-1]['text'])])\nreturn 'good'"
    cli.write("agents.py", agent_source(old, BAD))
    done = cli.run("--details", code=1)
    for number, name in enumerate(names):
        assert f"skipped {name}" in row(done.out, f"test{number}")
        assert f"skipped {name} (100% -> 0% of runs)" in done.out


def test_error_messages_are_escaped_too(cli: Cli):
    evil = "v[red]\x1b]0;owned\x07\x1b[45;5m\nend"
    cli.write("agents.py", agent_source(versions=(evil, evil)))
    same = cli.refused("run", "--old", "agents.py:old", "--new", "agents.py:new", says=("v[red]",))
    cli.write("agents.py", f"raise RuntimeError({evil!r})")
    raised = cli.refused(
        "run", "--old", "agents.py:old", "--new", "agents.py:new", says=("v[red]",)
    )
    for done in (same, raised):
        assert "\x1b]0;" not in done.err
        assert "\x1b[45;5m" not in done.err
        assert "\x07" not in done.err


def test_long_values_are_cut(cli: Cli):
    name = "n" * 2000
    cli.write("agents.py", agent_source(f"use({name!r})\nreturn 'good'", BAD))
    line = row(cli.run(code=1).out, "hard")
    assert "skipped nnnnn" in line
    assert "\u2026" in line or "..." in line
    assert len(line) < 500


KEYS = {
    "PLAIN": "sk-ant-SECRET-1234567890",
    "STRAY_NEWLINE": "sk-ant-HIDDEN-1234567890\n",  # the agent may well strip it
    "INNER_NEWLINE": "sk-ant-PRIVATE-12345\n67890-CLASSIFIED-abc",
    "LONG_ENOUGH_TO_BE_CUT": "sk-ant-PERSONAL-" + "x1" * 500,
}
SECRETS = ("SECRET", "HIDDEN", "PRIVATE", "CLASSIFIED", "PERSONAL")


@pytest.mark.parametrize("name", KEYS)
def test_api_keys_are_never_shown_in_an_error(name: str, cli: Cli, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(f"{name}_API_KEY", KEYS[name])
    monkeypatch.setenv("UNSET_API_KEY", "")  # must not replace the empty text everywhere
    key = f"__import__('os').environ['{name}_API_KEY'].strip()"
    cli.write("agents.py", f"raise ValueError('refused: ' + {key})")
    done = cli.run(code=2)
    assert "refused" in squash(done.err)
    assert not [secret for secret in SECRETS if secret in done.err]


def test_api_keys_are_never_shown_in_a_report(cli: Cli, monkeypatch: pytest.MonkeyPatch):
    for name, key in KEYS.items():
        monkeypatch.setenv(f"{name}_API_KEY", key)
    monkeypatch.setenv("UNSET_API_KEY", "")
    names = (
        f"['tool-' + __import__('os').environ[f'{{name}}_API_KEY'].strip() for name in {[*KEYS]}]"
    )
    cli.write("agents.py", agent_source(f"use(*{names})\nreturn 'good'", BAD))
    done = cli.run("--details", "--json", "report.json", code=1)
    assert "skipped tool-" in row(done.out, "hard")
    report = (cli.cwd / "report.json").read_text(encoding="utf-8")
    assert not [secret for secret in SECRETS if secret in done.out + done.err + report]


# End to end


def test_payease_demo(cli: Cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    out_dir = tmp_path / "runs"
    config = "examples/payease/agenttrial.yaml"
    done = cli("run", "--config", config, "--out-dir", out_dir, code=1)
    assert done.err == ""
    folder = saved_dir(done.out)

    # The same numbers as the library gives.
    monkeypatch.syspath_prepend(str(DEMO))
    agent = importlib.import_module("agent")

    async def with_the_library() -> tuple[agenttrial.SuiteVerdict, dict[str, agenttrial.PathDiff]]:
        suite = agenttrial.load_suite(DEMO / "tests.yaml")
        results = await agenttrial.run_suite(
            suite, old=agent.v1, new=agent.v2, runs_dir=tmp_path / "library"
        )
        scores = await agenttrial.score_results(results, suite)
        return agenttrial.decide(results, scores), agenttrial.diff_paths(results)

    verdict, diffs = asyncio.run(with_the_library())
    for test_id, test in verdict.tests.items():
        assert test.diff is not None and test.ci_low is not None and test.ci_high is not None
        assert test.cost_change is not None
        change = f"{test.diff * 100:+.0f}" if test.diff else "0"
        assert row(done.out, test_id) == (
            f"{test_id} {test.label} {test.old.passes}/{test.old.valid_runs} "
            f"{test.new.passes}/{test.new.valid_runs} "
            f"{change} pts ({test.ci_low * 100:+.0f}, {test.ci_high * 100:+.0f}) "
            f"{diffs[test_id].summary} {test.cost_change:+.0%}"
        )
    assert [test.label for test in verdict.tests.values()] == [
        "REGRESSION",
        "NO_CHANGE",
        "RUN_MORE",
    ]
    assert "-60 pts (-78, -33)" in row(done.out, "refund_failed_payment")
    for count in ("1 regression", "1 no change", "1 run more"):
        assert count in done.out
    assert re.search(r"total cost \$[\d.]+ \(simulated\)", done.out)
    assert "judge" in done.out.lower()  # the suite has rubrics

    again = cli("report", folder, code=1)
    assert again.out == done.out
    assert again.err == ""
