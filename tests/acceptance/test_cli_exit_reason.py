"""Acceptance tests for ADR-0003, "Keys": the last line, `exit 1: REGRESSION found`.

It is kept as it is only if all of it is ours: fixed words, verdict names and numbers. A key may
be one of those words. `agenttrial report` reads the line from a file that anyone can edit, so
anything else in it is redacted as everywhere. That file is the example of docs/json-report.md
here, so that no agent has to run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from process_helpers import bot, suite, write_bots
from test_cli_run import ROOT, Cli, isolated, last_line, saved_dir


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    yield from isolated(tmp_path, monkeypatch)


def save(cli: Cli, reason: str, code: int = 1) -> None:
    """A saved run in `saved` whose report gives this reason."""
    text = (ROOT / "docs" / "json-report.md").read_text(encoding="utf-8")
    found = re.search(r"^```json\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    assert found
    report: dict[str, Any] = json.loads(found[1])
    report |= {"exit_code": code, "exit_reason": reason, "interrupted": code == 130}
    cli.write("saved/report.json", json.dumps(report))


def shown(cli: Cli, code: int = 1) -> tuple[str, str, str]:
    """The last line, `exit_reason` of --json, and all that both commands wrote."""
    table = cli("report", "saved", "--details", code=code)
    data = cli("report", "saved", "--json", "-", code=code)
    said = table.out + table.err + data.out + data.err
    return last_line(table.out), json.loads(data.out)["exit_reason"], said


# A. All of it is ours


def test_run_says_regression_found_if_a_key_is_that_word(cli: Cli, monkeypatch: pytest.MonkeyPatch):
    cli.write("tests.yaml", suite(6, only="a"))
    write_bots(cli, "agent.py", bot("old"), bot("new", "return 'bad'"))
    monkeypatch.setenv("POSTGRES_PASSWORD", "REGRESSION")
    agents = ("--old", "agent.py:old", "--new", "agent.py:new")
    done = cli("run", *agents, "--json", "report.json", code=1)
    saved = cli.cwd / saved_dir(done.out) / "report.json"
    reasons = {
        name: json.loads(file.read_text(encoding="utf-8"))["exit_reason"]
        for name, file in (("--json", cli.cwd / "report.json"), ("saved", saved))
    }
    assert {"printed": last_line(done.out), **reasons} == {
        "printed": "exit 1: REGRESSION found",
        "--json": "REGRESSION found",
        "saved": "REGRESSION found",
    }


@pytest.mark.parametrize(
    ("key", "reason", "code"),
    [
        ("REGRESSION", "REGRESSION found", 1),
        ("INSUFFICIENT_DATA", "REGRESSION and INSUFFICIENT_DATA found", 1),
        ("REGRESSION", "no REGRESSION or INSUFFICIENT_DATA found", 0),
        ("NO_CHANGE", "no IMPROVEMENT or NO_CHANGE or RUN_MORE found", 0),
        # Its words are too short to be keys, but a key may have spaces.
        ("label is set", "no label is set to fail", 0),
        ("interrupted", "interrupted", 130),
    ],
)
def test_our_own_reasons_are_kept_if_a_key_is_in_them(
    key: str, reason: str, code: int, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    save(cli, reason, code)
    monkeypatch.setenv("POSTGRES_PASSWORD", key)
    printed, in_json, _ = shown(cli, code)
    assert (printed, in_json) == (f"exit {code}: {reason}", reason)


# B. Something in it is not ours

KEYS = {
    "a key": "atx-FAKE-hunter2-1234567890",
    # Only words of ours and a number, but not as we write them.
    "a key of our words": "REGRESSION-found-20270101",
}


@pytest.mark.parametrize("key", KEYS.values(), ids=list(KEYS))
@pytest.mark.parametrize(
    "reason",
    [
        "{}",
        "REGRESSION {} found",
        "REGRESSION found {}",
        "{} REGRESSION found",
        "REGRESSION found\n{}",
        "REGRESSION found{}",
        "no REGRESSION or {} found",
        "interrupted {} 12",
    ],
)
def test_a_planted_key_is_redacted(
    reason: str, key: str, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    planted, hidden = reason.format(key), reason.format("[redacted]")
    save(cli, planted)
    # As long as it is no key it is shown, so below it is redaction that hides it.
    printed, in_json, said = shown(cli)
    assert (printed, in_json) == (f"exit 1: {planted}".replace("\n", "\\n"), planted)
    assert said.count(key) == 2

    monkeypatch.setenv("ATX_API_KEY", key)
    printed, in_json, said = shown(cli)
    assert (printed, in_json) == (f"exit 1: {hidden}".replace("\n", "\\n"), hidden)
    assert key not in said


def test_one_foreign_word_ends_the_exception_for_the_whole_line(
    cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    """Else a key that is a word of ours would be shown inside text that somebody else wrote."""
    planted = KEYS["a key"]
    save(cli, f"REGRESSION found by bob with {planted}")
    monkeypatch.setenv("POSTGRES_PASSWORD", "REGRESSION")
    monkeypatch.setenv("ATX_API_KEY", planted)
    printed, in_json, said = shown(cli)
    hidden = "[redacted] found by bob with [redacted]"
    assert (printed, in_json) == (f"exit 1: {hidden}", hidden)
    assert planted not in said
