"""Acceptance tests for spec 008, rule 8 and `agenttrial report`: the saved report."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from test_cli_run import (
    DEMO,
    NEW,
    ROOT,
    SUITE,
    Cli,
    agent_source,
    isolated,
    last_line,
    lines_of,
    row,
    saved_dir,
)

import agenttrial
from agenttrial import PathDiff, TestVerdict
from agenttrial.runner import load_results

TOP = [
    "schema_version",
    "agenttrial_version",
    "run_id",
    "run_dir",
    "started_at",
    "finished_at",
    "old_version",
    "new_version",
    "interrupted",
    "stopped_reason",
    "settings",
    "counts",
    "tests",
    "identical_behavior",
    "cost",
    "judge",
    "exit_code",
    "exit_reason",
]
SETTINGS = [
    "suite",
    "old",
    "new",
    "old_dir",
    "new_dir",
    "runs",
    "concurrency",
    "max_cost_usd",
    "run_timeout_s",
    "judge",
    "confidence",
    "margin",
    "correction",
    "k",
    "min_valid_runs",
    "fail_on",
    "out_dir",
]


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


# The content


def test_report_matches_the_library(cli: Cli):
    report = cli.report()
    assert set(report) == set(TOP)
    assert set(report["settings"]) == set(SETTINGS)
    assert report["schema_version"] == 1
    assert report["agenttrial_version"] == agenttrial.__version__
    assert (report["old_version"], report["new_version"]) == ("one", "two")
    assert (report["interrupted"], report["stopped_reason"]) == (False, None)
    assert report["identical_behavior"] is False
    assert report["exit_code"] == 1
    assert "REGRESSION" in report["exit_reason"]
    assert {label: n for label, n in report["counts"].items() if n} == {
        "REGRESSION": 1,
        "RUN_MORE": 1,
    }
    assert report["cost"] == {"total_usd": pytest.approx(0.36), "simulated": "none"}
    assert report["judge"] == {"calls": 0, "cache_hits": 0}

    results = load_results(report["run_dir"])
    assert report["run_id"] == results.run_id
    for name in ("started_at", "finished_at"):
        assert datetime.fromisoformat(report[name]) == getattr(results, name)
    suite = agenttrial.load_suite("tests.yaml")
    scores = asyncio.run(agenttrial.score_results(results, suite))
    verdict, diffs = agenttrial.decide(results, scores), agenttrial.diff_paths(results)
    assert [test["test_id"] for test in report["tests"]] == ["hard", "easy"]
    for test in report["tests"]:
        assert set(test) == {"test_id", "verdict", "path", "scores"}
        assert TestVerdict.model_validate(test["verdict"]) == verdict.tests[test["test_id"]]
        assert PathDiff.model_validate(test["path"]) == diffs[test["test_id"]]
        assert set(test["verdict"]) == set(TestVerdict.model_fields)
        assert set(test["path"]) == set(PathDiff.model_fields)
    all_passed = {"passes": 6, "fails": 0, "errors": 0, "failed_checks": {}}
    all_failed = {"passes": 0, "fails": 6, "errors": 0, "failed_checks": {"reply_contains": 6}}
    assert [test["scores"] for test in report["tests"]] == [
        {"old": all_passed, "new": all_failed},
        {"old": all_passed, "new": all_passed},
    ]


def test_errors_and_costs_that_nobody_reported(cli: Cli):
    crash = "if agenttrial.current_run().run_index < 2:\n    raise RuntimeError('down')\n"
    cli.write("agents.py", agent_source("return 'good'", crash + "return 'bad'"))
    report = cli.report()
    assert report["cost"] == {"total_usd": None, "simulated": "none"}
    assert report["tests"][0]["scores"]["new"] == {
        "passes": 0,
        "fails": 4,
        "errors": 2,
        "failed_checks": {"reply_contains": 4},
    }


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [(True, True, "all"), (True, False, "partly"), (False, False, "none")],
)
def test_simulated_cost(old: bool, new: bool, expected: str, cli: Cli):
    usage = "agenttrial.record_usage(cost_usd=0.5, simulated={})\nreturn 'good'"
    cli.write("agents.py", agent_source(usage.format(old), usage.format(new)))
    assert cli.report("--runs", 1)["cost"] == {"total_usd": 2.0, "simulated": expected}


def test_budget_is_the_stopped_reason(cli: Cli):
    report = cli.report("--max-cost", 0.05)
    assert (report["stopped_reason"], report["interrupted"]) == ("budget", False)


def test_judge_calls_are_counted(cli: Cli):
    cli.write("tests.yaml", SUITE.replace("id: hard,", "id: hard, judge: Is polite,"))
    log = cli.fake_judge() / "judge.log"
    args = ("--judge", "anthropic:claude-haiku-5-5")
    # Each version always says the same, so one call each is enough.
    assert cli.report(*args)["judge"] == {"calls": 2, "cache_hits": 10}
    assert lines_of(log) == 2
    assert cli.report(*args)["judge"] == {"calls": 0, "cache_hits": 12}


def test_no_conversation_text(cli: Cli):
    tell = "agenttrial.tool(lambda card: 'RESULT-SECRET', name='pay')('CARD-SECRET')\n"
    crash = "if agenttrial.current_run().run_index == 0:\n    raise RuntimeError('ERROR-SECRET')\n"
    cli.write("agents.py", agent_source(new=f"{tell}{crash}return 'REPLY-SECRET'"))
    cli.write("tests.yaml", SUITE.replace("a hard question", "INPUT-SECRET"))
    cli.run("--json", "report.json", code=1)
    assert "SECRET" not in (cli.cwd / "report.json").read_text()


# Where it goes


def test_json_file_and_table(cli: Cli):
    done = cli.run("--json", "report.json", code=1)
    assert row(done.out, "hard")
    assert last_line(done.out).startswith("exit 1:")
    report = json.loads((cli.cwd / "report.json").read_text(encoding="utf-8"))
    saved = cli.cwd / saved_dir(done.out) / "report.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == report


def test_json_on_stdout_is_alone(cli: Cli):
    # Also if the agent prints.
    cli.write("agents.py", "print('loading')\n" + agent_source(new="print('thinking')\n" + NEW))
    done = cli.run("--json", "-", code=1)
    assert json.loads(done.out)["exit_code"] == 1
    assert not (cli.cwd / "-").exists()


# The documentation


def assert_same_keys(example: Any, real: Any, where: str = "report") -> None:
    if isinstance(real, dict):
        assert isinstance(example, dict), where
        # The labels, and the names of checks.
        if where.endswith((".counts", ".failed_checks")):
            return
        assert set(example) == set(real), where
        for key, value in real.items():
            assert_same_keys(example[key], value, f"{where}.{key}")
    elif isinstance(real, list) and real and isinstance(real[0], dict):
        assert isinstance(example, list) and example, where
        for one in example:
            assert_same_keys(one, real[0], f"{where}[]")


def test_documented_example_has_the_keys_of_a_real_report(cli: Cli):
    text = (ROOT / "docs" / "json-report.md").read_text(encoding="utf-8")
    found = re.search(r"^```json\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    assert found
    example = json.loads(found[1])
    done = cli("run", "--config", DEMO / "agenttrial.yaml", "--out-dir", "runs", "--json", "-")
    assert_same_keys(example, json.loads(done.out))
    assert example["identical_behavior"] is json.loads(done.out)["identical_behavior"] is False
    assert example["settings"]["fail_on"] == ["REGRESSION", "INSUFFICIENT_DATA"]
    assert re.search(r"^\| `identical_behavior` \|", text, re.MULTILINE), "not in the table"


# agenttrial report


@pytest.mark.parametrize(
    "args", [[], ["--details"], ["--json", "-"]], ids=["table", "details", "json"]
)
@pytest.mark.parametrize("runs", [6, 3], ids=["regression", "too little data"])
def test_saved_report_is_shown_the_same_way(args: list[str], runs: int, cli: Cli):
    cli.write("agenttrial.yaml", "confidence: 0.9")
    done = cli.run("--runs", runs, "--fail-on", "REGRESSION", *args)
    assert done.code == (1 if runs == 6 else 0)
    [folder] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    # Neither the agents nor the settings are needed any more.
    for name in ("agents.py", "tests.yaml", "agenttrial.yaml"):
        (cli.cwd / name).unlink()
    again = cli("report", folder.relative_to(cli.cwd), *args, code=done.code)
    assert again.out == done.out
    assert again.err == ""


def test_fail_on_of_the_run_still_counts(cli: Cli):
    done = cli.run("--fail-on", "RUN_MORE", code=1)
    again = cli("report", saved_dir(done.out), code=1)
    assert "RUN_MORE" in last_line(again.out)
    done = cli.run("--fail-on", "IMPROVEMENT", code=0)
    cli("report", saved_dir(done.out), code=0)
    # Also if the default would fail.
    done = cli.run("--runs", 3, "--fail-on", "REGRESSION", code=0)
    cli("report", saved_dir(done.out), code=0)


def test_report_of_a_moved_directory(cli: Cli):
    shutil.move(cli.cwd / saved_dir(cli.run().out), cli.cwd / "moved")
    for folder in ("moved", str(cli.cwd / "moved")):
        done = cli("report", folder, "--json", "copy.json", code=1)
        assert saved_dir(done.out) == folder
        assert row(done.out, "hard").startswith("hard REGRESSION")
        assert json.loads((cli.cwd / "copy.json").read_text())["run_dir"] == folder


def test_missing_report(cli: Cli):
    cli.refused("report", "nowhere", says=("nowhere",))
    (cli.cwd / "empty").mkdir()
    cli.refused("report", "empty", says=("empty",))
    cli.refused("report")


DAMAGE: dict[str, Callable[[str], str]] = {
    "empty": lambda text: "",
    "cut": lambda text: text[: len(text) // 2],
    "a list": lambda text: "[]",
    "not text": lambda text: "\ud83d".encode("utf-16", "surrogatepass").decode("latin-1"),
    "unknown version": lambda text: json.dumps({**json.loads(text), "schema_version": 2}),
    "bad test": lambda text: json.dumps({**json.loads(text), "tests": [{}]}),
    "missing key": lambda text: json.dumps(
        {k: v for k, v in json.loads(text).items() if k != "exit_code"}
    ),
}


def test_damaged_report(cli: Cli):
    folder = saved_dir(cli.run().out)
    file = cli.cwd / folder / "report.json"
    text = file.read_text(encoding="utf-8")
    for name, damage in DAMAGE.items():
        file.write_text(damage(text), encoding="latin-1")
        done = cli("report", folder, code=2)
        assert done.out.strip() == "", name
        assert "report" in done.err, name
