"""Acceptance tests for spec 008, rule 1: finding the old and the new agent."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from test_cli_run import NEW, OLD, Cli, agent_source, isolated, row, saved_dir

from agenttrial.runner import load_results


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


def replies(cli: Cli, out: str) -> tuple[set[str], set[str]]:
    """What the old and the new version answered, or how they crashed."""
    results = load_results(cli.cwd / saved_dir(out))
    old, new = (
        {run.outcome.error or run.turns[-1].text for test in tests for run in test}
        for tests in (
            [test.old for test in results.tests.values()],
            [test.new for test in results.tests.values()],
        )
    )
    return old, new


@pytest.mark.parametrize(
    ("file", "reference"),
    [
        ("agents.py", "agents.py"),
        ("agents.py", "./agents.py"),
        ("agents.py", "agents"),
        ("some/where/bot.py", "some/where/bot.py"),
        ("bots/support/bot.py", "bots.support.bot"),
        ("a folder/bot.py", "a folder/bot.py"),
        ("bot.py", "{cwd}/bot.py"),
    ],
)
def test_references(file: str, reference: str, cli: Cli):
    cli.write(file, agent_source())
    for package in ("bots", "bots/support"):
        if file.startswith("bots/"):
            cli.write(f"{package}/__init__.py", "")
    reference = reference.format(cwd=cli.cwd)
    done = cli("run", "--old", f"{reference}:old", "--new", f"{reference}:new", code=1)
    assert row(done.out, "hard").startswith("hard REGRESSION 6/6 0/6")


def test_siblings_can_be_imported(cli: Cli):
    cli.write("bots/helpers.py", "ANSWER = 'good'")
    cli.write("bots/bot.py", "from helpers import ANSWER\n" + agent_source(old="return ANSWER"))
    cli("run", "--old", "bots/bot.py:old", "--new", "bots/bot.py:new", code=1)


CHECKOUT = """\
{imports}
import agenttrial

@agenttrial.agent(version={name!r})
async def bot(messages):
    {inside}
    return " ".join([{name!r}, ANSWER, MORE])
"""
IMPORTS = "from tools import ANSWER; from helpers.core import MORE"


def write_checkouts(cli: Cli, *, lazy: bool = False) -> None:
    """Two versions of the same project: every file has the same name in both."""
    for name in ("base", "head"):
        source = CHECKOUT.format(
            name=name, imports="" if lazy else IMPORTS, inside=IMPORTS if lazy else ""
        )
        cli.write(f"{name}/agent.py", source)
        cli.write(f"{name}/tools.py", f"ANSWER = 'tools-of-{name}'")
        cli.write(f"{name}/helpers/__init__.py", "")
        cli.write(f"{name}/helpers/core.py", f"MORE = 'core-of-{name}'")


def expected(name: str) -> str:
    return f"{name} tools-of-{name} core-of-{name}"


def test_two_checkouts_use_their_own_modules(cli: Cli):
    write_checkouts(cli)
    done = cli("run", "--old", "base/agent.py:bot", "--new", "head/agent.py:bot")
    assert replies(cli, done.out) == ({expected("base")}, {expected("head")})


@pytest.mark.parametrize("here", ["base", "head"])
def test_two_checkouts_when_one_is_the_current_directory(
    here: str, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    # Its modules are importable for both agents, but the file's own directory comes first.
    write_checkouts(cli)
    monkeypatch.chdir(cli.cwd / here)
    paths = {
        name: "agent.py" if name == here else f"../{name}/agent.py" for name in ("base", "head")
    }
    done = cli(
        *("run", "--suite", "../tests.yaml", "--out-dir", "../runs"),
        *("--old", f"{paths['base']}:bot", "--new", f"{paths['head']}:bot"),
    )
    monkeypatch.chdir(cli.cwd)
    [folder] = (cli.cwd / "runs").iterdir()
    assert replies(cli, f"saved to {folder}") == ({expected("base")}, {expected("head")}), done


def test_late_import_never_gets_the_other_versions_module(cli: Cli):
    # Importing a sibling only when called may fail, but must not mix up the versions.
    write_checkouts(cli, lazy=True)
    done = cli("run", "--old", "base/agent.py:bot", "--new", "head/agent.py:bot")
    for name, found in zip(("base", "head"), replies(cli, done.out), strict=True):
        [reply] = found
        assert reply == expected(name) or reply.startswith(("ModuleNotFoundError", "ImportError"))


BROKEN = {
    "exits.py": "raise SystemExit(0)",
    "raises.py": "raise RuntimeError('no database')",
    "syntax.py": "def (",
    "needs.py": "import a_missing_package",
    "things.py": "def plain(messages): return 'hi'\nTEXT = 'hi'\nNOTHING = None",
}


@pytest.mark.parametrize(
    ("reference", "says"),
    [
        ("nowhere.py:old", ("nowhere.py",)),
        ("nowhere:old", ("nowhere",)),
        ("bots.nowhere:old", ("bots",)),
        (".:old", (".",)),
        ("agents.py:nope", ("nope",)),
        ("agents:nope", ("nope",)),
        ("agents.py", ("agents.py",)),
        ("agents.py:", ("agents.py",)),
        (":old", (":old",)),
        ("", ()),
        ("things.py:plain", ("things.py:plain", "function")),
        ("things.py:TEXT", ("things.py:TEXT", "str")),
        ("things.py:NOTHING", ("things.py:NOTHING", "None")),
        ("exits.py:old", ("exits.py", "SystemExit")),
        ("raises.py:old", ("raises.py", "RuntimeError", "no database")),
        ("raises:old", ("raises", "RuntimeError", "no database")),
        ("syntax.py:old", ("syntax.py", "SyntaxError")),
        ("needs.py:old", ("needs.py", "a_missing_package")),
    ],
)
@pytest.mark.parametrize("side", ["old", "new"])
def test_bad_reference(side: str, reference: str, says: tuple[str, ...], cli: Cli):
    for name, text in BROKEN.items():
        cli.write(name, text)
    good = {"old": "agents.py:old", "new": "agents.py:new", side: reference}
    cli.refused("run", "--old", good["old"], "--new", good["new"], says=says)


@pytest.mark.parametrize("missing", ["old", "new"])
def test_missing_reference(missing: str, cli: Cli):
    given = "new" if missing == "old" else "old"
    cli.refused("run", f"--{given}", f"agents.py:{given}", says=(missing,))


def test_equal_versions(cli: Cli):
    cli.refused("run", "--old", "agents.py:old", "--new", "agents.py:old", says=("version", "one"))
    cli.write("agents.py", agent_source(OLD, NEW, versions=("same-1", "same-1")))
    cli.refused("run", "--old", "agents.py:old", "--new", "agents.py:new", says=("same-1",))
