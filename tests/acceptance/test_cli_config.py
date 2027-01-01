"""Acceptance tests for spec 008, rule 2: agenttrial.yaml, flags, and checking them all first."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_cli_run import SUITE, Cli, agent_source, isolated, row, saved_dir

AGENTS = ("--old", "agents.py:old", "--new", "agents.py:new")
CONFIG = "old: agents.py:old\nnew: agents.py:new\n"


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


def test_config_in_the_current_directory_is_used(cli: Cli):
    cli.write("agenttrial.yaml", CONFIG + "runs: 7\n")
    assert row(cli("run", code=1).out, "hard").startswith("hard REGRESSION 7/7 0/7")


def test_explicit_config_replaces_the_default_one(cli: Cli):
    cli.write("agenttrial.yaml", "nonsense: true")
    cli.write("other.yaml", CONFIG + "runs: 8\n")
    assert " 8/8 0/8 " in row(cli("run", "--config", "other.yaml", code=1).out, "hard")


def test_explicit_config_must_exist(cli: Cli):
    cli.refused("run", *AGENTS, "--config", "nowhere.yaml", says=("nowhere.yaml",))
    cli.refused("run", *AGENTS, "--config", "agenttrial.yaml", says=("agenttrial.yaml",))


def test_paths_are_relative_to_where_they_are_written(cli: Cli):
    cli.write("project/bot.py", agent_source())
    cli.write("project/cases.yaml", SUITE.replace("hard,", "in_project,"))
    config = "old: bot.py:old\nnew: bot.py:new\nsuite: cases.yaml\nout_dir: results\nruns: 5\n"
    cli.write("project/agenttrial.yaml", config)
    done = cli("run", "--config", "project/agenttrial.yaml")
    assert " 5/5 0/5 " in row(done.out, "in_project")
    assert (cli.cwd / saved_dir(done.out)).resolve().parent == cli.cwd / "project" / "results"

    # Each flag on its own, next to a config that sets the other paths.
    done = cli("run", "--config", "project/agenttrial.yaml", "--suite", "tests.yaml")
    assert row(done.out, "hard")
    done = cli("run", "--config", "project/agenttrial.yaml", "--out-dir", "results")
    assert (cli.cwd / saved_dir(done.out)).resolve().parent == cli.cwd / "results"
    cli.write("project/agenttrial.yaml", config.replace("old: bot.py", "old: nowhere.py"))
    done = cli("run", "--config", "project/agenttrial.yaml", "--old", "project/bot.py:old")
    assert " 5/5 0/5 " in row(done.out, "in_project")


def test_runs_override_every_test(cli: Cli):
    cli.write("tests.yaml", SUITE.replace("id: hard,", "id: hard, runs: 9,"))
    out = cli("run", *AGENTS).out
    assert " 9/9 0/9 " in row(out, "hard")
    assert " 6/6 6/6 " in row(out, "easy")
    for args in ([], ["--runs", "5"]):
        cli.write("agenttrial.yaml", "runs: 7" if not args else "runs: 8")
        out = cli("run", *AGENTS, *args).out
        n = 5 if args else 7
        assert f" {n}/{n} 0/{n} " in row(out, "hard")
        assert f" {n}/{n} {n}/{n} " in row(out, "easy")


FROM_CONFIG = {
    "runs": 5,
    "concurrency": 2,
    "max_cost_usd": 3.5,
    "run_timeout_s": 30,
    "judge": "anthropic:model-a",
    "confidence": 0.9,
    "margin": 0.3,
    "correction": "none",
    "k": 3,
    "fail_on": ["RUN_MORE", "INSUFFICIENT_DATA"],
}
FROM_FLAGS = {
    "runs": 6,
    "concurrency": 3,
    "max_cost_usd": 4,
    "run_timeout_s": 40.5,
    "judge": "anthropic:model-b",
    "confidence": 0.8,
    "margin": 0.1,
    "fail_on": ["IMPROVEMENT"],
}
FLAGS = {"max_cost_usd": "--max-cost", "run_timeout_s": "--timeout"}


def settings_of(cli: Cli, *args: object) -> dict[str, Any]:
    done = cli("run", *AGENTS, "--json", "-", *args)
    assert done.code in (0, 1), done
    return json.loads(done.out)["settings"]


def test_flags_override_the_config(cli: Cli):
    cli.fake_judge()
    cli.write("agenttrial.yaml", json.dumps(FROM_CONFIG))  # JSON is YAML too
    settings = settings_of(cli)
    assert {name: settings[name] for name in FROM_CONFIG} == FROM_CONFIG

    flags: list[object] = []
    for name, value in FROM_FLAGS.items():
        for one in value if isinstance(value, list) else [value]:
            flags += [FLAGS.get(name, "--" + name.replace("_", "-")), one]
    settings = settings_of(cli, *flags)
    assert {name: settings[name] for name in FROM_CONFIG} == {**FROM_CONFIG, **FROM_FLAGS}


def test_defaults(cli: Cli):
    settings = settings_of(cli)
    for name in ("suite", "old", "new", "old_dir", "new_dir", "out_dir"):
        settings.pop(name)
    assert settings == {
        "runs": None,
        "concurrency": 5,
        "max_cost_usd": None,
        "run_timeout_s": 120,
        "judge": None,
        "confidence": 0.95,
        "margin": 0.2,
        "correction": "bonferroni",
        "k": 5,
        "min_valid_runs": 5,
        "fail_on": ["REGRESSION", "INSUFFICIENT_DATA"],
    }


def test_empty_fail_on_never_fails(cli: Cli):
    cli.write("agenttrial.yaml", "fail_on: []")
    assert "REGRESSION" in row(cli("run", *AGENTS, code=0).out, "hard")
    cli("run", *AGENTS, "--fail-on", "REGRESSION", code=1)


def test_fail_on_in_the_config_replaces_the_default(cli: Cli):
    cli.write("agenttrial.yaml", "fail_on: [REGRESSION]\nruns: 3")
    done = cli("run", *AGENTS, "--json", "report.json", code=0)
    assert " INSUFFICIENT_DATA " in row(done.out, "hard")
    report = json.loads((cli.cwd / "report.json").read_text(encoding="utf-8"))
    assert report["settings"]["fail_on"] == ["REGRESSION"]
    cli("run", *AGENTS, "--fail-on", "INSUFFICIENT_DATA", code=1)


def test_timeout_is_used(cli: Cli):
    slow = "import asyncio\nawait asyncio.sleep(30)\nreturn 'good'"
    cli.write("agents.py", agent_source(new=slow))
    done = cli("run", *AGENTS, "--timeout", 0.05, "--runs", 1, "--concurrency", 4, code=1)
    assert " 1/1 0/0 " in row(done.out, "hard")


@pytest.mark.parametrize(
    ("line", "key"),
    [
        ("run: 5", "run"),
        ("max_cost: 5", "max_cost"),
        ("runs: 5\nruns: 6", "runs"),
        ("runs: '5'", "runs"),
        ("runs: true", "runs"),
        ("runs: 2.5", "runs"),
        ("runs: 0", "runs"),
        ("concurrency: 0", "concurrency"),
        ("max_cost_usd: -1", "max_cost_usd"),
        ("max_cost_usd: .nan", "max_cost_usd"),
        ("max_cost_usd: .inf", "max_cost_usd"),
        ("max_cost_usd: '1'", "max_cost_usd"),
        ("run_timeout_s: 0", "run_timeout_s"),
        ("confidence: 1", "confidence"),
        ("confidence: 0", "confidence"),
        ("confidence: '0.9'", "confidence"),
        ("confidence: true", "confidence"),
        ("margin: 0", "margin"),
        ("margin: 1.1", "margin"),
        ("correction: holm", "correction"),
        ("k: 0", "k"),
        ("fail_on: REGRESSION", "fail_on"),
        ("fail_on: [regression]", "fail_on"),
        ("fail_on: [REGRESSION, 5]", "fail_on"),
        ("suite: 5", "suite"),
        ("old: [agents.py]", "old"),
        ("judge: 5", "judge"),
        ("out_dir: 5", "out_dir"),
        ("old_dir: 5", "old_dir"),
        ("new_dir: [a]", "new_dir"),
    ],
)
def test_bad_config_value(line: str, key: str, cli: Cli):
    cli.write("agenttrial.yaml", line)
    cli.refused("run", *AGENTS, says=("agenttrial.yaml", key))


@pytest.mark.parametrize("text", ["- runs", "just text", "runs: [", "runs: \x00"])
def test_config_that_is_no_mapping(text: str, cli: Cli):
    cli.write("agenttrial.yaml", text)
    cli.refused("run", *AGENTS, says=("agenttrial.yaml",))


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--runs", 0),
        ("--runs", 2.5),
        ("--concurrency", 0),
        ("--max-cost", -1),
        ("--max-cost", "nan"),
        ("--max-cost", "inf"),
        ("--timeout", 0),
        ("--timeout", "inf"),
        ("--confidence", 0),
        ("--confidence", 1),
        ("--confidence", 95),
        ("--confidence", "nan"),
        ("--confidence", "high"),
        ("--margin", 0),
        ("--margin", 20),
        ("--fail-on", "regression"),
        ("--fail-on", ""),
    ],
)
def test_bad_flag_costs_no_runs(flag: str, value: object, cli: Cli):
    cli.refused("run", *AGENTS, flag, value, says=(flag.strip("-").split("-")[0],))


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("nowhere.yaml", None),
        ("bad.yaml", "suite: x"),
        ("bad.yaml", ""),
        ("bad.yaml", SUITE.replace("expect", "expects", 1)),
    ],
    ids=["missing", "no tests", "empty", "unknown field"],
)
def test_bad_suite(name: str, text: str | None, cli: Cli):
    if text is not None:
        cli.write(name, text)
    cli.refused("run", *AGENTS, "--suite", name, says=(name,))


# The judge


@pytest.mark.parametrize(
    "judge",
    ["anthropic", "anthropic:", "openai:gpt-9", ":claude-haiku-5-5", "claude-haiku-5-5", ""],
)
def test_unknown_judge(judge: str, cli: Cli):
    cli.fake_judge()
    cli.refused("run", *AGENTS, "--judge", judge, says=("judge",))


def test_judge_without_package_or_key(cli: Cli, monkeypatch: pytest.MonkeyPatch):
    judge = ("--judge", "anthropic:claude-haiku-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-FAKE")
    cli.refused("run", *AGENTS, *judge, says=("anthropic",))
    cli.fake_judge()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    cli.refused("run", *AGENTS, *judge, says=("ANTHROPIC_API_KEY",))
