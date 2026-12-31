"""What the acceptance tests leave open about the report and its output."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agenttrial.cli import app
from agenttrial.cli.report import load_report

AGENTS = """\
import agenttrial

@agenttrial.agent(version="one")
async def old(messages):
    return "good"

@agenttrial.agent(version="two")
async def new(messages):
    return "bad"
"""
SUITE = """\
suite: small
defaults: {runs: 6}
tests:
  - {id: hard, input: hi, judge: Is polite, expect: {reply_contains: [good]}}
"""
# Refuses everything, so that both versions' rubrics fail.
JUDGE = """\
from types import SimpleNamespace


class AsyncAnthropic:
    def __init__(self, **_):
        self.messages = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def create(self, **_):
        part = SimpleNamespace(type="text", text='{"passed": false, "reason": "rude"}')
        return SimpleNamespace(stop_reason="end_turn", content=[part])
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "cli_unit_agents.py").write_text(AGENTS)
    (tmp_path / "tests.yaml").write_text(SUITE)
    (tmp_path / "anthropic.py").write_text(JUDGE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    monkeypatch.delitem(sys.modules, "anthropic", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-FAKE")
    return tmp_path


def run(*args: str) -> str:
    agents = ["--old", "cli_unit_agents.py:old", "--new", "cli_unit_agents.py:new"]
    done = CliRunner().invoke(app, ["run", *agents, *args])
    assert done.exit_code in (0, 1), done.stderr
    return done.stdout


def test_a_judge_that_says_no_is_a_failed_check(project: Path):
    import json

    report = json.loads(run("--judge", "anthropic:some-model", "--json", "-"))
    assert report["tests"][0]["scores"]["old"]["failed_checks"] == {"judge": 6}


def test_small_cost_is_not_shown_as_zero(project: Path):
    source = AGENTS.replace('return "', 'agenttrial.record_usage(cost_usd=0.0001)\n    return "')
    (project / "cli_unit_agents.py").write_text(source)
    assert "total cost $0.0012" in run()


@pytest.mark.parametrize("command", ["run", "report"])
def test_unwritable_json_path_prints_no_exit_reason(command: str, project: Path):
    """ "exit 0" or "exit 1" followed by exit code 2 would mislead."""
    if command == "run":
        args = ["run", "--old", "cli_unit_agents.py:old", "--new", "cli_unit_agents.py:new"]
    else:
        run()
        (saved,) = (project / ".agenttrial" / "runs").iterdir()
        args = ["report", str(saved)]
    done = CliRunner().invoke(app, [*args, "--json", "no-such-dir/report.json"])
    assert done.exit_code == 2, done.stdout
    assert "exit " not in done.stdout
    assert "no-such-dir" in done.stderr


def test_load_report_redacts(project: Path, monkeypatch: pytest.MonkeyPatch):
    source = AGENTS.replace('version="one"', 'version="value-123456"')
    (project / "cli_unit_agents.py").write_text(source)
    run()
    (saved,) = (project / ".agenttrial" / "runs").iterdir()
    # The file was written before this value counted as a key.
    assert "value-123456" in (saved / "report.json").read_text()
    monkeypatch.setenv("SOME_API_KEY", "value-123456")
    assert load_report(str(saved)).old_version == "[redacted]"


@pytest.mark.parametrize("args", [(), ("--json", "-")], ids=["table", "json"])
def test_closed_stdout_is_exit_2_without_a_message(args: tuple[str, ...], project: Path):
    command = [sys.executable, "-c", "from agenttrial.cli import app; app()", "run", *args]
    command += ["--old", "cli_unit_agents.py:old", "--new", "cli_unit_agents.py:new"]
    (project / "tests.yaml").write_text(SUITE.replace("judge: Is polite, ", ""))
    read, write = os.pipe()
    os.close(read)  # as in `agenttrial run | true`
    try:
        done = subprocess.run(command, stdout=write, stderr=subprocess.PIPE, timeout=60)
    finally:
        os.close(write)
    assert (done.returncode, done.stderr) == (2, b"")
