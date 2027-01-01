"""Acceptance tests for ADR-0003, "Keys": the forms of a key that redaction finds.

Besides the exact value: its JSON-escaped form, its Python repr form, and a number that equals
a key of digits only. What is not covered on purpose, such as base64, has no test here. All keys
are made up.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from process_helpers import suite
from test_cli_run import Cli, Result, isolated, row, squash

from agenttrial.format import Conversation, ToolCall
from agenttrial.runner import load_results

HIDDEN = "[redacted]"
AGENTS = ("run", "--old", "agents.py:old", "--new", "agents.py:new", "--json", "report.json")
NEVER_FAILS = ("--fail-on", "REGRESSION")

# JSON and repr escape the first two differently, and only JSON escapes the third.
TEXT_KEYS = {
    "ATX_QUOTED_API_KEY": 'gT7"kq2\\Zp9x',
    "ATX_BOTH_API_KEY": "it's\"9\\Wq4v",
    "ATX_ACCENT_PASSWORD": "pässwort99",
}
# Every form of them ends with one of these, also once it is escaped again in a file, and also
# in a file name made from it. Nothing else here contains them.
ENDS = ("Zp9x", "Wq4v", "wort99")

PIN = 48291377
NUMBER_KEYS = {
    "ATX_PIN_TOKEN": str(PIN),
    "ATX_ZERO_TOKEN": "0482913",  # the number 482913 has 6 digits, and is hidden
    "ATX_FIVE_TOKEN": "0012345",  # the number 12345 has 5, and is not
    "ATX_SHORT_SECRET": "000500",
}
ORDINARY: dict[str, Any] = {
    "amount": 500,
    "amount_as_float": 500.0,
    "five_digits": 12345,
    "digits_before": 148291377,
    "digits_after": 482913770,
    "digits_around": 1482913779,
    "fraction": 48291377.5,
    "negative": -48291377,
    "others": [0, 1, 1.0, True, False, None, {"deep": [500, 148291377]}],
}


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


def set_keys(monkeypatch: pytest.MonkeyPatch, keys: dict[str, str]) -> None:
    for name, value in keys.items():
        monkeypatch.setenv(name, value)


def run_folder(cli: Cli) -> Path:
    [folder] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    return folder


def typed(value: Any) -> str:
    """As JSON, because in Python 1, 1.0 and True are equal."""
    return json.dumps(value, sort_keys=True)


def calls_of(run: Conversation) -> dict[str, ToolCall]:
    return {call.name: call for turn in run.turns for call in turn.tool_calls}


def inside(data: Any) -> Iterator[Any]:
    """Every value in this JSON, and every key of its objects."""
    if isinstance(data, dict):
        for key, value in data.items():
            yield key
            yield from inside(value)
    elif isinstance(data, list):
        for value in data:
            yield from inside(value)
    else:
        yield data


# What the agents say

USE = """\
import json, os
from dataclasses import dataclass

import agenttrial


def use(name, result, **args):
    return agenttrial.tool(lambda **_: result, name=name)(**args)
"""

AGENT = f"""\
{USE}
TEXT_KEYS = {{name: os.environ[name] for name in {list(TEXT_KEYS)!r}}}
PIN, ZERO = int(os.environ["ATX_PIN_TOKEN"]), int(os.environ["ATX_ZERO_TOKEN"])
FORMS = {{
    "json": json.dumps,
    "unicode": lambda value: json.dumps(value, ensure_ascii=False),
    "repr": repr,
}}


@dataclass
class Login:
    key: str


def refuse(**_):
    raise RuntimeError(f"refused {{TEXT_KEYS}}")


def tell():
    for name, key in TEXT_KEYS.items():
        for form, write in FORMS.items():
            text = write({{"key": key}})
            use(f"{{form}} {{name}}", f"before {{text}} after", text=text)
        use(f"object {{name}}", Login(key))
    use(f"named {{json.dumps(TEXT_KEYS)}}", None)
    try:
        agenttrial.tool(refuse, name="refuse")()
    except RuntimeError:
        pass
    numbers = {{"pin": PIN, "deep": [1, {{"list": [PIN, float(PIN)]}}], "zero": ZERO}}
    use("numbers", numbers, **numbers)
    use("bare number", PIN, pin=float(PIN))
    use("ordinary", {ORDINARY!r}, **{ORDINARY!r})
    if agenttrial.current_run().run_index == 1:
        raise RuntimeError(f"failed with {{TEXT_KEYS}}")
    return "good " + " ".join(write(TEXT_KEYS) for write in FORMS.values())


@agenttrial.agent(version="old " + json.dumps(TEXT_KEYS["ATX_QUOTED_API_KEY"]))
def old(messages):
    use(f"only old {{json.dumps(list(TEXT_KEYS.values()))}}", None)  # so the details name it
    return tell()


@agenttrial.agent(version="new " + repr(TEXT_KEYS["ATX_QUOTED_API_KEY"]))
def new(messages):
    return tell()
"""


@dataclass(frozen=True)
class Told:
    """One run of the command with agents that tell their keys in every covered form."""

    done: Result
    folder: Path  # of the saved run
    files: dict[str, str]  # by name, with the one of --json
    names: list[str]

    def runs(self, number: int) -> list[Conversation]:
        test = load_results(self.folder).tests["leaks"]
        return [test.old[number], test.new[number]]


@pytest.fixture(scope="module")
def told(tmp_path_factory: pytest.TempPathFactory) -> Told:
    """Shared, as starting processes is slow. The tests only read it."""
    place = tmp_path_factory.mktemp("forms")
    in_folder = contextlib.contextmanager(isolated)
    with pytest.MonkeyPatch.context() as patch, in_folder(place, patch) as cli:
        cli.write("agents.py", AGENT)
        cli.write("tests.yaml", suite(6, leaks="a"))
        set_keys(patch, TEXT_KEYS | NUMBER_KEYS)
        done = cli(*AGENTS, "--details", *NEVER_FAILS, code=0)
        folder = run_folder(cli)
        paths = [*folder.rglob("*")]
        files = [path for path in paths if path.is_file()] + [cli.cwd / "report.json"]
        return Told(
            done=done,
            folder=folder,
            files={str(path.relative_to(cli.cwd)): path.read_text("utf-8") for path in files},
            names=[folder.name, *(str(path.relative_to(folder)) for path in paths)],
        )


# 1. No covered form is saved or shown


def test_no_form_of_a_key_is_in_a_file_a_name_or_the_output(told: Told):
    assert len([name for name in told.files if re.search(r"/\d\.json$", name)]) == 12
    said = {**told.files, "stdout": told.done.out, "stderr": told.done.err}
    said["names"] = "\n".join(told.names)
    for name, text in told.files.items():
        # Escaped once less than in the file.
        strings = [value for value in inside(json.loads(text)) if isinstance(value, str)]
        said[f"strings in {name}"] = "\n".join(strings)
    found = [(end, where) for end in ENDS for where, text in said.items() if end in text]
    assert found == []
    assert f'only old ["{HIDDEN}", "{HIDDEN}", "{HIDDEN}"]' in told.done.out


@pytest.mark.parametrize("name", TEXT_KEYS)
def test_escaped_keys_in_tool_calls_are_replaced_and_the_rest_stays(name: str, told: Told):
    shown = {"json": f'{{"key": "{HIDDEN}"}}', "repr": f"{{'key': '{HIDDEN}'}}"}
    shown["unicode"] = shown["json"]
    for run in told.runs(0):
        calls = calls_of(run)
        for form, text in shown.items():
            assert calls[f"{form} {name}"].args == {"text": text}, form
            assert calls[f"{form} {name}"].result == f"before {text} after", form
        assert calls[f"object {name}"].result == f"Login(key='{HIDDEN}')"


def test_escaped_keys_in_replies_errors_names_and_versions_are_replaced(told: Told):
    hidden = dict.fromkeys(TEXT_KEYS, HIDDEN)
    for run in told.runs(0):
        calls = calls_of(run)
        assert f"named {json.dumps(hidden)}" in calls
        assert calls["refuse"].error == f"RuntimeError: refused {hidden}"
        as_json = json.dumps(hidden)
        assert run.turns[-1].text == f"good {as_json} {as_json} {hidden}"
    for run in told.runs(1):
        assert run.outcome.error == f"RuntimeError: failed with {hidden}"
    report = json.loads(told.files["report.json"])
    versions = (report["old_version"], report["new_version"])
    assert versions == (f'old "{HIDDEN}"', f"new '{HIDDEN}'")


def test_numbers_equal_to_a_key_are_replaced_at_any_depth(told: Told):
    numbers = {"pin": HIDDEN, "deep": [1, {"list": [HIDDEN, HIDDEN]}], "zero": HIDDEN}
    for run in told.runs(0):
        calls = calls_of(run)
        assert calls["numbers"].args == numbers
        assert calls["numbers"].result == numbers
        assert calls["bare number"].args == {"pin": HIDDEN}
        assert calls["bare number"].result == HIDDEN
    for name, text in told.files.items():
        values = [value for value in inside(json.loads(text)) if not isinstance(value, bool)]
        assert PIN not in values, name
        assert 482913 not in values, name
    for text in (told.done.out, told.done.err, *told.names):
        assert not re.search(rf"(?<!\d){PIN}(?!\d)", text)


# 2. Ordinary numbers stay


def test_ordinary_numbers_stay_numbers_next_to_hidden_ones(told: Told):
    for run in told.runs(0):
        calls = calls_of(run)
        assert typed(calls["ordinary"].args) == typed(ORDINARY)
        assert typed(calls["ordinary"].result) == typed(ORDINARY)
        assert calls["bare number"].result == HIDDEN  # so numbers were looked at


def test_digit_keys_are_compared_exactly_and_odd_ones_do_no_harm(
    cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    """A float can't hold 2**53 + 1, and Python's int() refuses the last two keys."""
    key = 2**53 + 1
    set_keys(
        monkeypatch,
        {"ATX_BIG_TOKEN": str(key), "ATX_LONG_TOKEN": "9" * 5000, "ATX_ODD_TOKEN": "²" * 8},
    )
    values = [key, key - 1, float(key - 1), key + 1]
    agents = "".join(
        f"\n\n@agenttrial.agent(version={side!r})\ndef {side}(messages):\n"
        f"    use('pay', {values!r})\n    return 'good'\n"
        for side in ("old", "new")
    )
    cli.write("agents.py", f"{USE}{agents}")
    cli.write("tests.yaml", suite(1, only="a"))
    cli(*AGENTS, *NEVER_FAILS, code=0)
    [run] = load_results(run_folder(cli)).tests["only"].old
    assert typed(calls_of(run)["pay"].result) == typed([HIDDEN, *values[1:]])


# 3. Redaction comes after scoring

ESCAPED = json.dumps(TEXT_KEYS["ATX_QUOTED_API_KEY"])
REPR = repr(TEXT_KEYS["ATX_BOTH_API_KEY"])

# The agents don't read the variables, so that they do the same with and without them.
PAYING = f"""\
{USE}

def act(text, right):
    use("pay", {{"paid": {PIN}}}, pin={PIN} if right else {PIN + 1})
    if not right:
        return "Sorry"
    return {ESCAPED!r} if "json" in text else {REPR!r}


@agenttrial.agent(version="one")
def old(messages):
    return act(messages[-1]["text"], True)


@agenttrial.agent(version="two")
def new(messages):
    return act(messages[-1]["text"], messages[-1]["text"].startswith("keep"))
"""
RULES: dict[str, dict[str, Any]] = {
    "number": {"args": {"pay": {"pin": PIN}}},
    "json": {"reply_contains": [ESCAPED]},
    "repr": {"reply_contains": [REPR]},
}


def what_was_found(report: dict[str, Any]) -> dict[str, Any]:
    """The report without what differs from one time to the next."""
    found = {k: v for k, v in report.items() if k not in ("run_id", "run_dir")}
    del found["started_at"], found["finished_at"]
    for test in found["tests"]:
        del test["verdict"]["latency_change"]
        for side in ("old", "new"):
            del test["verdict"][side]["mean_latency_ms"]
    return found


def test_verdicts_about_escaped_keys_and_numbers_are_the_same_with_the_variable(
    cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    cli.write("agents.py", PAYING)
    tests = [
        {"id": f"{kind}-{rule}", "input": f"{kind} {rule}", "expect": expect}
        for kind in ("break", "keep")
        for rule, expect in RULES.items()
    ]
    cli.write("tests.yaml", json.dumps({"suite": "s", "defaults": {"runs": 6}, "tests": tests}))
    reports: list[dict[str, Any]] = []
    for number, keys in enumerate(({}, TEXT_KEYS | NUMBER_KEYS)):
        set_keys(monkeypatch, keys)
        done = cli(*AGENTS, "--out-dir", f"runs-{number}", code=1)
        for rule in RULES:
            assert row(done.out, f"break-{rule}").split()[1:4] == ["REGRESSION", "6/6", "0/6"]
            assert row(done.out, f"keep-{rule}").split()[2:4] == ["6/6", "6/6"]
        reports.append(json.loads((cli.cwd / "report.json").read_text("utf-8")))
    without, with_keys = map(what_was_found, reports)
    for report, folder in ((without, "runs-0"), (with_keys, "runs-1")):
        assert report["settings"].pop("out_dir") == folder
    assert with_keys == without

    # It did hide them, so the same verdicts are no accident.
    [folder] = (cli.cwd / "runs-1").iterdir()
    saved = load_results(folder).tests
    assert calls_of(saved["keep-number"].old[0])["pay"].args == {"pin": HIDDEN}
    assert saved["keep-json"].old[0].turns[-1].text == f'"{HIDDEN}"'
    assert saved["keep-repr"].old[0].turns[-1].text == f"'{HIDDEN}'"


# 4. Errors while loading


def test_keys_in_an_error_while_loading_are_not_shown(cli: Cli, monkeypatch: pytest.MonkeyPatch):
    set_keys(monkeypatch, TEXT_KEYS)
    settings = f"{{name: os.environ[name] for name in {list(TEXT_KEYS)!r}}}"
    cli.write("agents.py", f"import os\nraise RuntimeError('bad settings ' + str({settings}))\n")
    done = cli(*AGENTS, code=2)
    assert done.out.strip() == ""
    assert [end for end in ENDS if end in done.err] == []
    assert squash(f"bad settings {dict.fromkeys(TEXT_KEYS, HIDDEN)}") in squash(done.err)


# 5. Saved runs can still be read


def test_a_saved_run_with_hidden_numbers_can_be_reported_again(told: Told, cli: Cli):
    """By a command that doesn't know the keys."""
    assert calls_of(told.runs(0)[0])["bare number"].result == HIDDEN
    again = cli("report", told.folder, "--json", "again.json", code=0)
    assert row(again.out, "leaks") == row(told.done.out, "leaks")
    report = json.loads((cli.cwd / "again.json").read_text("utf-8"))
    first = json.loads(told.files["report.json"])
    assert report.pop("run_dir") == str(told.folder)
    del first["run_dir"]
    assert report == first
