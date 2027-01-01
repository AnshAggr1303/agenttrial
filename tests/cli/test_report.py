"""What the acceptance tests leave open about the report and its output."""

import os
import subprocess
import sys
from datetime import UTC, datetime
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest
from pydantic import AwareDatetime, BaseModel
from typer.testing import CliRunner

import agenttrial.cli.text
from agenttrial.cli import app
from agenttrial.cli.render import print_report
from agenttrial.cli.report import Report, _outcome, _redacted, is_own_reason, load_report
from agenttrial.verdict.models import Label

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


SECRET = "value-123456"


def filled(annotation: Any) -> Any:
    """A value of this type, with the secret in every text that isn't one of our words."""
    kind, args = get_origin(annotation), get_args(annotation)
    if kind is Literal:
        return args[0]
    if kind is list:
        return [filled(args[0])]
    if kind is dict:
        return {"ours": filled(args[1])}
    if args:  # `X | None`, or with constraints
        return filled(args[0])
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        fields = annotation.model_fields.items()
        return annotation.model_construct(**{n: filled(f.annotation) for n, f in fields})
    values: dict[Any, Any] = {str: SECRET, int: 1, float: 1.0, bool: True}
    values[AwareDatetime] = datetime.now(UTC)
    return values[annotation]


def test_every_text_field_of_the_report_is_redacted(monkeypatch: pytest.MonkeyPatch):
    """Also a field that is added later: this fills the report from its types."""
    monkeypatch.setenv("SOME_API_KEY", SECRET)
    report = filled(Report)
    assert SECRET in report.model_dump_json()
    shown = _redacted(report).model_dump_json()
    assert SECRET not in shown
    assert shown == report.model_dump_json().replace(SECRET, "[redacted]")


def test_our_own_words_stay(monkeypatch: pytest.MonkeyPatch):
    report = filled(Report)
    report.stopped_reason = "budget"
    report.counts = {"REGRESSION": 1}
    for number, word in enumerate(("budget", "REGRESSION", "run_id", "INSUFFICIENT_DATA")):
        monkeypatch.setenv(f"ATX_{number}_PASSWORD", word)
    shown = _redacted(report)
    assert shown == report


def test_every_reason_that_we_write_is_recognised_as_ours():
    labels: tuple[Label, ...] = get_args(Label)
    subsets = [list(s) for size in range(len(labels) + 1) for s in combinations(labels, size)]
    # Every order of two and three, the whole list backwards, and one named twice.
    orders = [list(o) for size in (2, 3) for o in permutations(labels, size)]
    orders += [list(reversed(labels)), ["REGRESSION", "REGRESSION"]]
    reasons = {"interrupted"}
    for fail_on in subsets + orders:
        for found in subsets:
            counts: dict[Label, int] = {label: 3 if label in found else 0 for label in labels}
            reasons.add(_outcome(counts, fail_on)[1])
    assert "no label is set to fail" in reasons
    assert "REGRESSION and RUN_MORE found" in reasons
    assert [reason for reason in reasons if not is_own_reason(reason)] == []


@pytest.mark.parametrize(
    "reason",
    [
        "",
        "found",
        "no  found",
        "REGRESSION",
        "REGRESSION found ",
        " REGRESSION found",
        "REGRESSION found\n",
        "interrupted\n",
        "no label is set to fail\n",
        "REGRESSION found again",
        "1 REGRESSION found",
        "REGRESSION found 12",
        "regression found",
        "BROKEN found",
        "REGRESSION and BROKEN found",
        "REGRESSION or RUN_MORE found",
        "no REGRESSION and RUN_MORE found",
        "REGRESSION and REGRESSION found",
        "REGRESSION\nfound",
    ],
)
def test_a_near_miss_is_not_ours(reason: str):
    assert not is_own_reason(reason)


def test_a_whole_report_looks_up_the_keys_once(project: Path, monkeypatch: pytest.MonkeyPatch):
    run()
    [run_dir] = (project / ".agenttrial" / "runs").iterdir()
    lookups: list[None] = []
    real = agenttrial.cli.text._secrets

    def counted() -> list[str]:
        lookups.append(None)
        return real()

    monkeypatch.setattr(agenttrial.cli.text, "_secrets", counted)
    report = load_report(str(run_dir))
    assert len(lookups) == 1
    print_report(report, details=True)
    assert len(lookups) == 2
