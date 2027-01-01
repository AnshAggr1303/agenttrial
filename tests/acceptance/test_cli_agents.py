"""Acceptance tests for spec 008, rule 1: finding the old and the new agent.

Two files, folders and checkouts are in test_process_verdicts.py and test_process_directories.py.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_cli_run import (
    IDENTICAL,
    NEW,
    OLD,
    Cli,
    Result,
    agent_source,
    isolated,
    row,
    saved_dir,
    squash,
)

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
        ("agents.py", "agents"),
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


BROKEN = {
    "exits.py": "raise SystemExit(0)",
    "raises.py": "raise RuntimeError('no database')",
    "syntax.py": "def (",
    "needs.py": "import a_missing_package",
    "things.py": agent_source() + "\ndef plain(messages): return 'hi'\nTEXT = 'hi'\nNOTHING = None",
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
def test_bad_reference(reference: str, says: tuple[str, ...], cli: Cli):
    for name, text in BROKEN.items():
        cli.write(name, text)
    # It is the reference of either version that can be wrong.
    for side in ("old", "new") if reference.startswith(("nowhere", "agents.py:nope")) else ("new",):
        given = {"old": "agents.py:old", "new": "agents.py:new", side: reference}
        cli.refused("run", "--old", given["old"], "--new", given["new"], says=says)


@pytest.mark.parametrize("missing", ["old", "new"])
def test_missing_reference(missing: str, cli: Cli):
    given = "new" if missing == "old" else "old"
    cli.refused("run", f"--{given}", f"agents.py:{given}", says=(missing,))


def test_equal_versions(cli: Cli):
    cli.refused("run", "--old", "agents.py:old", "--new", "agents.py:old", says=("version", "one"))
    cli.write("same.py", agent_source(OLD, NEW, versions=("same-1", "same-1")))
    cli.refused("run", "--old", "same.py:old", "--new", "same.py:new", says=("same-1",))


# Agents for the tests below. Every agent records its calls.

ONE_TEST = """\
suite: small
tests:
  - {id: hard, input: a question, expect: {reply_contains: [good]}}
"""

TOP = """\
import os
import sys
from pathlib import Path

import agenttrial

HERE = Path(__file__).resolve().parent
"""
AGENT = """

@agenttrial.agent(version={version!r})
async def {name}(messages):
    with (HERE / "calls.log").open("a") as log:
        log.write("called\\n")
    {inside}
    return {answer}
"""

both_ways = pytest.mark.parametrize(
    ("old", "new"), [("good", "BROKEN"), ("BROKEN", "good")], ids=["worse", "better"]
)


def write_agents(
    cli: Cli, file: str, setup: str = "", *, top: str = "", inside: str = "pass", **answers: str
) -> None:
    """A file with an agent for each of the answers, which are expressions."""
    source = f"{top}\n{TOP}{setup}\n"
    for name, answer in answers.items():
        source += AGENT.format(version=f"version-{name}", name=name, inside=inside, answer=answer)
    cli.write(file, source)


def compare(cli: Cli, old: str, new: str, *args: object, runs: int = 6) -> Result:
    suite = cli.write("tests.yaml", ONE_TEST)
    where = ("--suite", suite, "--out-dir", cli.cwd / "runs", "--runs", runs)
    return cli("run", "--old", old, "--new", new, *where, *args)


def assert_right_verdict(done: Result, old: str = "good", new: str = "BROKEN") -> None:
    start, code = {
        ("good", "BROKEN"): ("hard REGRESSION 6/6 0/6 ", 1),
        ("BROKEN", "good"): ("hard IMPROVEMENT 0/6 6/6 ", 0),
    }[old, new]
    assert done.code == code, done
    assert row(done.out, "hard").startswith(start)
    assert done.err == ""


def assert_both_good(done: Result, cli: Cli) -> None:
    """Two equivalent agents: nothing on stderr but the note that they are."""
    assert done.code == 0, done
    assert replies(cli, done.out) == ({"good"}, {"good"})
    assert row(done.out, "hard").startswith("hard RUN_MORE 6/6 6/6 0 pts")
    assert squash(done.err) == squash(IDENTICAL)


# A module name in the config starts at the config's directory, one in a flag here.


@both_ways
def test_one_reference_can_mean_two_files(old: str, new: str, cli: Cli):
    write_agents(cli, "agent.py", bot=repr(new))
    write_agents(cli, "conf/agent.py", bot=repr(old))
    source = (cli.cwd / "conf/agent.py").read_text().replace("version-bot", "version-before")
    cli.write("conf/agent.py", source)
    for folder in (".", "conf"):
        cli.write(f"{folder}/pyproject.toml", "")
    cli.write("tests.yaml", ONE_TEST)
    config = cli.write("conf/agenttrial.yaml", "old: agent:bot\nsuite: ../tests.yaml\n")
    done = cli("run", "--config", config, "--new", "agent:bot", "--runs", 6)
    [line] = done.err.splitlines()  # where each starts
    assert_right_verdict(Result(done.code, done.out, ""), old, new)
    assert "conf" in line


@pytest.mark.parametrize("flag", ["old", "new"])
def test_module_of_the_config_is_not_found_from_here(flag: str, cli: Cli):
    write_agents(cli, "sub/agent.py", old="'good'", new="'good'")
    other = "new" if flag == "old" else "old"
    text = f"{other}: agent:{other}\nsuite: ../tests.yaml\n"
    cli.write("pyproject.toml", "")  # so that nobody has to ask where they start
    config = cli.write("sub/agenttrial.yaml", text)
    done = cli.refused("run", "--config", config, f"--{flag}", f"agent:{flag}", says=("agent",))
    assert re.search(r"import|found|no module", done.err, re.IGNORECASE)


@pytest.mark.parametrize("config", ["agenttrial.yaml", "{cwd}/agenttrial.yaml", "sub/a.yaml"])
def test_equal_module_names_from_one_directory(config: str, cli: Cli):
    folder = "sub/" if config.startswith("sub/") else ""
    write_agents(cli, f"{folder}agent.py", old="'good'", new="'BROKEN'")
    text = f"old: agent:old\nnew: agent:{'new' if folder else 'nope'}\nsuite: tests.yaml\n"
    config = config.format(cwd=cli.cwd)
    cli.write(config, text)
    cli.write(f"{folder}tests.yaml", ONE_TEST)
    flags = () if folder else ("--new", "agent:new")
    assert_right_verdict(cli("run", "--config", config, "--runs", 6, *flags))


@pytest.mark.parametrize(
    "other", ["linked/agent.py", "links/link.py", "bots/AGENT.py", "BOTS/agent.py"]
)
def test_one_file_named_in_two_ways(other: str, cli: Cli):
    write_agents(cli, "bots/agent.py", old="'good'", new="'BROKEN'")
    (cli.cwd / "linked").symlink_to(cli.cwd / "bots")
    (cli.cwd / "links").mkdir()
    (cli.cwd / "links/link.py").symlink_to(cli.cwd / "bots/agent.py")
    if not (cli.cwd / other).exists():
        pytest.skip("upper and lower case differ here")
    assert_right_verdict(compare(cli, "bots/agent.py:old", f"{other}:new"))


# One file


@pytest.mark.parametrize(
    ("old", "new", "prompts"),
    [("good", "BROKEN", "from .prompts"), ("BROKEN", "good", "from bots.{}.prompts")],
    ids=["worse", "better"],
)
def test_one_file_imports_both_versions(old: str, new: str, prompts: str, cli: Cli):
    for version, answer in (("v1", old), ("v2", new)):
        cli.write(f"bots/{version}/prompts.py", f"ANSWER = {answer!r}")
        setup = f"{prompts.format(version)} import ANSWER"
        write_agents(cli, f"bots/{version}/agent.py", setup, **{version: "ANSWER"})
    cli.write("agent.py", "from bots.v1.agent import v1\nfrom bots.v2.agent import v2\n")
    assert_right_verdict(compare(cli, "agent.py:v1", "agent.py:v2"), old, new)


# The agents' modules stay loaded during the runs, also those of the agent file itself.

LATE = """\
import pickle

from pydantic import BaseModel


class Out(BaseModel):
    item: 'Item'


class Item(BaseModel):
    word: str


class Word(str):
    pass


def sibling():
    from atx_sibling import Word
    return Word('good')


LATE = {
    "forward": lambda: Out(item={'word': 'good'}).item.word,
    "pickle": lambda: pickle.loads(pickle.dumps(Word('good'))),
    "pickle_sibling": lambda: pickle.loads(pickle.dumps(sibling())),
    "sibling": sibling,
}
"""
POSTPONED = """\
import dataclasses
from typing import ClassVar, get_type_hints

from pydantic import TypeAdapter


@dataclasses.dataclass
class Out:
    item: Item


@dataclasses.dataclass
class Item:
    word: str


def replaced():
    @dataclasses.dataclass
    class Late:
        kind: ClassVar[str] = 'late'
        word: str = 'good'

    return dataclasses.replace(Late()).word


LATE = {
    "hints": lambda: get_type_hints(Out)['item']('good').word,
    "adapter": lambda: TypeAdapter(Out).validate_python({'item': {'word': 'good'}}).item.word,
    "dataclass": replaced,
}
"""


@pytest.mark.parametrize("file", ["agent.py", "my-bot.2.py"])
@pytest.mark.parametrize("postponed", [False, True], ids=["plain", "postponed annotations"])
def test_modules_stay_usable_during_the_runs(postponed: bool, file: str, cli: Cli):
    cli.write("atx_sibling.py", "class Word(str):\n    pass")
    top = "from __future__ import annotations" if postponed else ""
    # The name of the case, if it doesn't work, is in the reply.
    answer = "' '.join(word() if word() == 'good' else name for name, word in LATE.items())"
    write_agents(cli, file, POSTPONED if postponed else LATE, top=top, old=answer, new=answer)
    done = compare(cli, f"{file}:old", f"{file}:new")
    good = " ".join(["good"] * (3 if postponed else 4))
    assert replies(cli, done.out) == ({good}, {good})


def test_package_module_imports_a_sibling_during_the_runs(cli: Cli):
    cli.write("bots/atx_sibling.py", "WORD = 'good'")
    inside = "from .atx_sibling import WORD"
    write_agents(cli, "bots/agent.py", inside=inside, first="WORD", second="WORD")
    assert_both_good(compare(cli, "bots.agent:first", "bots.agent:second"), cli)


# The agent file may change sys.path, the current directory and the environment


@both_ways
def test_one_file_may_add_two_checkouts_to_the_path(old: str, new: str, cli: Cli):
    for name, answer in (("one", old), ("two", new)):
        cli.write(f"checkout-{name}/atx_{name}.py", f"ANSWER = {answer!r}")
    add = "sys.path.insert(0, str(HERE / 'checkout-{}'))"
    setup = f"{add.format('one')}\n{add.format('two')}\nimport atx_one, atx_two"
    write_agents(cli, "agent.py", setup, one="atx_one.ANSWER", two="atx_two.ANSWER")
    assert_right_verdict(compare(cli, "agent.py:one", "agent.py:two"), old, new)


KEY = "sk-ant-test-FAKE-old-1234567890"


def test_environment_and_directory_are_there_during_the_runs(cli: Cli):
    """What the agent file changes, also for `environ` itself and for a subprocess."""
    cli.write("a/word.txt", "good")
    cli.write(".env", f"ATX_API_KEY={KEY}\n")
    setup = """\
from os import environ
os.chdir('a')
for line in (HERE / '.env').read_text().split():
    os.environ.setdefault(*line.split('=', 1))"""
    child = "import os; print(os.environ.get('ATX_API_KEY'))"
    inside = (
        "import subprocess; child = subprocess.run("
        f"[sys.executable, '-I', '-S', '-c', {child!r}], capture_output=True, text=True).stdout"
    )
    same = f"environ.get('ATX_API_KEY') == child.strip() == {KEY!r}"
    answer = f"open('word.txt').read() if {same} else 'bad'"
    write_agents(cli, "agent.py", setup, inside=inside, old=answer, new=answer)
    assert_both_good(compare(cli, "agent.py:old", "agent.py:new", runs=6), cli)


def test_key_in_an_import_error_is_not_printed(cli: Cli):
    # Our messages hide the keys in the environment. This one is only in the agent's.
    fails = (
        f"os.environ['ATX_API_KEY'] = {KEY!r}\n"
        "raise RuntimeError(f'refused {os.environ[\"ATX_API_KEY\"]}')"
    )
    write_agents(cli, "agent.py", fails, old="'good'", new="'good'")
    references = ("--old", "agent.py:old", "--new", "agent.py:new")
    done = cli.refused("run", *references, says=("RuntimeError: refused",))
    assert KEY not in done.err
