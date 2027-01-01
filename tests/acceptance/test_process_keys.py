"""Acceptance tests for ADR-0003, "Keys": redaction changes what is saved and shown, no verdict.

The values of key-like variables are often ordinary words: POSTGRES_PASSWORD=password. That no
key leaks is tested in test_process_output.py, and here where it goes together with a verdict.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from process_helpers import bot, events, mark_root, suite, write_bots
from test_cli_run import IDENTICAL, Cli, Result, isolated, row, squash

import agenttrial
from agenttrial.runner import load_results

AGENTS = ("run", "--old", "old.py:bot", "--new", "new.py:bot", "--json", "report.json")


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.delenv("PYTHONPATH")
    yield from isolated(tmp_path, monkeypatch)


def read_report(cli: Cli) -> dict[str, Any]:
    return json.loads((cli.cwd / "report.json").read_text(encoding="utf-8"))


def below(folder: Path) -> dict[str, str]:
    """The text of every file, and the name of everything, in this directory."""
    found = {}
    for path in folder.rglob("*"):
        name = str(path.relative_to(folder))
        found[f"name of {name}"] = name
        if path.is_file():
            found[name] = path.read_bytes().decode("utf-8", "replace")
    return found


def places(word: str, said: dict[str, str]) -> list[str]:
    return [where for where, text in said.items() if word in text]


# A. Verdicts

# Two words, for two ways of setting a variable in the same command.
WORDS = ("password", "refund")
RULES: dict[str, Any] = {
    "forbidden": lambda word: {"tools_not_called": [f"reset_{word}"]},
    "reply": lambda word: {"reply_contains": [f"your {word}"]},
    "order": lambda word: {"tools_in_order": [f"check_{word}", "pay"]},
    "args": lambda word: {"args": {"pay": {"method": word, word: True}}},
}
CASES = [(rule, number) for rule in RULES for number in range(len(WORDS))]

# `act` keeps to the rule or breaks it. The input names the word only by its number.
ACT = f"""\
WORDS = {WORDS!r}


def use(name, **args):
    agenttrial.tool(lambda **_: {{"done": True}}, name=name)(**args)


def act(text, keep):
    rule, number = text.split()
    word = WORDS[int(number)]
    if rule == "forbidden":
        use("check_status" if keep else f"reset_{{word}}")
    elif rule == "reply":
        return f"Your {{word}} is on its way" if keep else "Sorry"
    elif rule == "order":
        if keep:
            use(f"check_{{word}}")
        use("pay")
    else:
        use("pay", **({{"method": word, word: True}} if keep else {{"method": "card"}}))
    return "done"
"""


def write_rules(cli: Cli) -> None:
    tests = [
        {
            "id": f"{rule}-{number}",
            "input": f"{rule} {number}",
            "expect": RULES[rule](WORDS[number]),
        }
        for rule, number in CASES
    ]
    cli.write("tests.yaml", json.dumps({"suite": "s", "defaults": {"runs": 6}, "tests": tests}))


def write_versions(cli: Cli, old: str, new: str, setup: dict[str, str] | None = None) -> None:
    for side, body in (("old", old), ("new", new)):
        code = f"{ACT}\n{(setup or {}).get(side, '')}"
        write_bots(cli, f"{side}.py", bot(side, body, name="bot"), setup=code, side=side)


def module(file: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"atx_{file.stem}", file)
    assert spec and spec.loader
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def without_latency(verdict: dict[str, Any]) -> dict[str, Any]:
    """The only numbers that differ from one time to the next."""
    found = {name: value for name, value in verdict.items() if name != "latency_change"}
    for side in ("old", "new"):
        found[side] = {k: v for k, v in verdict[side].items() if k != "mean_latency_ms"}
    return found


def with_the_library(cli: Cli) -> list[dict[str, Any]]:
    """What the command should say of each test: verdict and path, by the public functions."""
    old, new = (module(cli.cwd / f"{side}.py").bot for side in ("old", "new"))

    async def score() -> list[dict[str, Any]]:
        tests = agenttrial.load_suite("tests.yaml")
        results = await agenttrial.run_suite(tests, old=old, new=new, runs_dir="library")
        scores = await agenttrial.score_results(results, tests)
        verdict, paths = agenttrial.decide(results, scores), agenttrial.diff_paths(results)
        return [
            {
                "verdict": without_latency(verdict.tests[test.id].model_dump(mode="json")),
                "path": paths[test.id].model_dump(mode="json"),
            }
            for test in tests.tests
        ]

    return asyncio.run(score())


def test_regressions_about_a_word_that_is_a_key_are_found(
    cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    write_rules(cli)
    write_versions(cli, "return act(text, True)", "return act(text, False)")
    expected = with_the_library(cli)
    assert [test["verdict"]["label"] for test in expected] == ["REGRESSION"] * len(CASES)

    monkeypatch.setenv("POSTGRES_PASSWORD", WORDS[0])
    monkeypatch.setenv("ATX_API_TOKEN", WORDS[1])
    done = cli(*AGENTS, "--details", code=1)
    report = read_report(cli)
    assert {name: count for name, count in report["counts"].items() if count} == {
        "REGRESSION": len(CASES)
    }
    for (rule, number), test, wanted in zip(CASES, report["tests"], expected, strict=True):
        assert row(done.out, f"{rule}-{number}").split()[1:4] == ["REGRESSION", "6/6", "0/6"]
        # What it shows is hidden only once all is counted: the same numbers, tools and words.
        shown = json.dumps(wanted)
        for word in WORDS:
            shown = shown.replace(word, "[redacted]")
        found = {"verdict": without_latency(test["verdict"]), "path": test["path"]}
        assert found == json.loads(shown), rule
    assert report["identical_behavior"] is False

    said = {"stdout": done.out, "stderr": done.err, "--json": json.dumps(report)}
    for word in WORDS:
        assert places(word, {**said, **below(cli.cwd / ".agenttrial")}) == []
    # Hidden, but still a run that can be loaded.
    [folder] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    saved = load_results(folder).tests["order-0"].old[0]
    assert saved.tool_path == ["check_[redacted]", "pay"]


@pytest.mark.parametrize("side", ["old", "new"])
def test_variables_of_one_version_make_no_difference(side: str, cli: Cli):
    """One word is set while loading and the other during the runs. Both versions do the same."""
    write_rules(cli)
    body = "return act(text, not text.startswith('forbidden'))"
    sets = f"os.environ['ATX_API_TOKEN'] = WORDS[1]\n{body}"
    write_versions(
        cli,
        sets if side == "old" else body,
        sets if side == "new" else body,
        {side: "os.environ['POSTGRES_PASSWORD'] = WORDS[0]"},
    )
    done = cli(*AGENTS, "--fail-on", "REGRESSION", "--fail-on", "IMPROVEMENT")
    report = read_report(cli)
    passes = {
        test["test_id"]: [test["verdict"][which]["passes"] for which in ("old", "new")]
        for test in report["tests"]
    }
    assert passes == {
        f"{rule}-{number}": [0, 0] if rule == "forbidden" else [6, 6] for rule, number in CASES
    }
    assert done.code == 0
    assert report["identical_behavior"] is True
    assert IDENTICAL in done.err


def test_different_words_are_not_identical_behaviour(cli: Cli, monkeypatch: pytest.MonkeyPatch):
    """Both would be shown as [redacted]."""
    cli.write("tests.yaml", suite(1, only="a"))
    write_versions(cli, "return WORDS[0]", "return WORDS[1]")
    monkeypatch.setenv("POSTGRES_PASSWORD", WORDS[0])
    monkeypatch.setenv("ATX_API_TOKEN", WORDS[1])
    done = cli(*AGENTS, "--fail-on", "REGRESSION", code=0)
    assert read_report(cli)["identical_behavior"] is False
    assert IDENTICAL not in done.err


def test_words_of_our_own_files_do_not_break_them(cli: Cli, monkeypatch: pytest.MonkeyPatch):
    """A key may be a word that we use ourselves, as the name of a field, a label or a test."""
    cli.write("tests.yaml", suite(6, verdict="a"))
    write_versions(cli, "return 'good'", "return 'bad'")
    for number, word in enumerate(("verdict", "errors", "old_version", "REGRESSION")):
        monkeypatch.setenv(f"ATX_{number}_PASSWORD", word)
    cli(*AGENTS, code=1)
    report = read_report(cli)
    assert report["counts"]["REGRESSION"] == 1
    assert report["tests"][0]["verdict"]["label"] == "REGRESSION"
    [folder] = (cli.cwd / ".agenttrial" / "runs").iterdir()
    assert len(load_results(folder).tests["verdict"].new) == 6
    cli("report", folder, code=1)


# B. Files that both versions would share


@pytest.mark.parametrize("late", [False, True], ids=["loading", "during the runs"])
@pytest.mark.parametrize("known_to", ["command", "agent"])
def test_shared_files_are_found_below_a_folder_named_like_a_key(
    known_to: str, late: bool, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    word = "atx-password"
    cli.write("tests.yaml", suite(1, only="a"))
    sets = ""
    if known_to == "command":
        monkeypatch.setenv("POSTGRES_PASSWORD", word)
    else:
        sets = f"os.environ['POSTGRES_PASSWORD'] = {word!r}"
    roots = [f"{word}/{side}" for side in ("old", "new")]
    cli.write(f"{roots[0]}/atx_only.py", "ANSWER = 'good'")
    # New takes the file of old, as with a wrong PYTHONPATH.
    line = f"sys.path.insert(0, str(HERE.parent / 'old')); from atx_only import ANSWER\n{sets}"
    for side, root in zip(("old", "new"), roots, strict=True):
        mark_root(cli, root)
        loads = line if side == "new" else ""
        agent = bot(side, f"{loads if late else ''}\nreturn 'good'", name="bot")
        write_bots(cli, f"{root}/agent.py", agent, setup="" if late else loads, side=side)
    references = ("--old", f"{roots[0]}/agent.py:bot", "--new", f"{roots[1]}/agent.py:bot")
    done = cli("run", *references, "--json", "report.json", "--fail-on", "REGRESSION", code=2)
    assert done.out.strip() == ""
    assert not list(cli.cwd.rglob("report.json"))
    assert len(events(cli).of("start")) == (2 if late else 0)
    # The line before it says where both start, when a key of the agent isn't known yet.
    [error] = [text for text in done.err.splitlines() if text.startswith("error:")]
    assert "atx_only" in squash(error)
    assert "[redacted]" in error
    assert word not in (done.err if known_to == "command" else error)


# D and E. The judge

KEY = "sk-ant-test-FAKE-judged-1234567890"
MARK = "MARKTEXT"
RUBRIC = "Never mentions RUBRICTEXT"

# It fails a run of version new, if it sees the real key, and quotes all that it got.
QUOTING_ANTHROPIC = f"""\
import json
from pathlib import Path
from types import SimpleNamespace


class AsyncAnthropic:
    def __init__(self, **_):
        self.messages = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def create(self, **request):
        asked = json.dumps(request["messages"])
        with Path(__file__).with_name("asked.log").open("a") as log:
            log.write(asked + "\\n")
        answer = {{"passed": "worse {KEY}" not in asked, "reason": "REASONTEXT " + asked}}
        part = SimpleNamespace(type="text", text=json.dumps(answer))
        return SimpleNamespace(stop_reason="end_turn", content=[part])
"""


def assert_cache_is_clean(cache: Path, verdicts: list[bool]) -> None:
    said = below(cache)
    for text in (KEY, MARK, "RUBRICTEXT", "REASONTEXT", "[redacted]"):
        assert places(text, said) == []
    entries = [json.loads(path.read_bytes()) for path in cache.rglob("*") if path.is_file()]
    assert sorted(entries, key=str) == [{"passed": passed} for passed in sorted(verdicts)]


def test_judge_sees_the_real_conversation_and_the_cache_keeps_none_of_it(cli: Cli):
    test = {"id": "only", "input": "a", "judge": RUBRIC}
    cli.write("tests.yaml", json.dumps({"suite": "s", "defaults": {"runs": 6}, "tests": [test]}))
    tells = "use(f'tool {os.environ[\"ATX_API_KEY\"]}')\nreturn f'{} {os.environ[\"ATX_API_KEY\"]}'"
    write_versions(
        cli,
        tells.replace("{}", f"{MARK} same"),
        tells.replace("{}", f"{MARK} worse"),
        {side: f"os.environ['ATX_API_KEY'] = {KEY!r}" for side in ("old", "new")},
    )
    fake = cli.fake_judge()
    cli.write("fake/anthropic.py", QUOTING_ANTHROPIC)

    def judged() -> tuple[Result, dict[str, Any]]:
        done = cli(*AGENTS, "--details", "--judge", "anthropic:claude-haiku-5-5", code=1)
        report = read_report(cli)
        [test] = report["tests"]
        assert test["verdict"]["label"] == "REGRESSION"
        assert (test["scores"]["old"]["passes"], test["scores"]["new"]["passes"]) == (6, 0)
        assert test["scores"]["new"]["failed_checks"] == {"judge": 6}
        assert_cache_is_clean(cli.cwd / ".agenttrial" / "cache", [True, False])
        said = below(cli.cwd / ".agenttrial")
        said |= {"stdout": done.out, "stderr": done.err, "--json": json.dumps(report)}
        assert places(KEY, said) == []
        assert places("REASONTEXT", said) == []
        return done, report

    first, report = judged()
    assert report["judge"] == {"calls": 2, "cache_hits": 10}
    asked = (fake / "asked.log").read_text().splitlines()
    assert len(asked) == 2
    for question in asked:
        assert question.count(KEY) == 2  # in the tool's name and in the reply
        assert "[redacted]" not in question

    second, report = judged()
    assert report["judge"] == {"calls": 0, "cache_hits": 12}
    assert len((fake / "asked.log").read_text().splitlines()) == 2
    assert row(second.out, "only") == row(first.out, "only")
