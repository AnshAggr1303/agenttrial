"""Acceptance tests for spec 008, rule 1: finding the old and the new agent.

Both must be in one file until each version runs in a process of its own (#24). That file is
plain Python: it is loaded once, and may import the agents from anywhere.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterator
from importlib.machinery import ModuleSpec
from importlib.util import spec_from_loader
from pathlib import Path
from types import ModuleType

import pytest
from test_cli_run import (
    IDENTICAL,
    NEW,
    OLD,
    Cli,
    Result,
    agent_source,
    isolated,
    lines_of,
    row,
    saved_dir,
    squash,
)

from agenttrial.runner import load_results


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)
    # `isolated` doesn't find packages without __init__.py.
    for name in modules_below(tmp_path.resolve()):
        del sys.modules[name]


def modules_below(directory: Path) -> set[str]:
    """The names of the loaded modules that come from this directory."""
    found = set()
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        try:
            locations = [file] if file else list(getattr(module, "__path__", None) or [])
        except KeyError:  # a package without __init__.py whose parent is gone: a leftover
            found.add(name)
            continue
        # Not resolved: too slow for every module, and `directory` has no symlinks.
        if any(
            os.path.abspath(location).startswith(f"{directory}{os.sep}") for location in locations
        ):
            found.add(name)
    return found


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
@pytest.mark.parametrize("side", ["old", "new"])
def test_bad_reference(side: str, reference: str, says: tuple[str, ...], cli: Cli):
    for name, text in BROKEN.items():
        cli.write(name, text)
    # The other one is in the same file, unless that is missing.
    file = f"{reference.partition(':')[0].removesuffix('.py')}.py"
    file = file if file in BROKEN else "agents.py"
    given = {"old": f"{file}:old", "new": f"{file}:new", side: reference}
    done = cli.refused("run", "--old", given["old"], "--new", given["new"], says=says)
    assert "#24" not in done.err


@pytest.mark.parametrize("missing", ["old", "new"])
def test_missing_reference(missing: str, cli: Cli):
    given = "new" if missing == "old" else "old"
    cli.refused("run", f"--{given}", f"agents.py:{given}", says=(missing,))


def test_equal_versions(cli: Cli):
    cli.refused("run", "--old", "agents.py:old", "--new", "agents.py:old", says=("version", "one"))
    cli.write("same.py", agent_source(OLD, NEW, versions=("same-1", "same-1")))
    cli.refused("run", "--old", "same.py:old", "--new", "same.py:new", says=("same-1",))


# Agents for the tests below. Every file records that it was executed, every agent its calls.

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
with (HERE / "loads.log").open("a") as log:
    log.write("loaded\\n")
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


# Two files: refused

TWO_CHECKOUTS = (
    "Comparing two checkouts isn't supported yet (#24). Put both versions in one project, "
    "e.g. two @agenttrial.agent objects with different prompts or models."
)


def refused(cli: Cli, old: str, new: str, says: str = TWO_CHECKOUTS) -> Result:
    suite = cli.write("tests.yaml", ONE_TEST)
    args = ("--old", old, "--new", new, "--suite", suite, "--runs", 1)
    return cli.refused("run", *args, says=(says,))


def assert_nothing_loaded(cli: Cli) -> None:
    assert [str(log) for log in cli.cwd.rglob("loads.log")] == []


# What agents of two checkouts do in practice. None of it may matter, as nothing is executed.
SETUPS = {
    "plain": "",
    "shared module": "sys.path.insert(0, str(HERE.parent)); from atx_shared import ANSWER",
    "chdir": "os.chdir(HERE)",
    "pydantic": """\
from pydantic import BaseModel
class Out(BaseModel):
    item: 'Item'
class Item(BaseModel):
    word: str
""",
    "fails": "raise RuntimeError('executed')",
}


@pytest.mark.parametrize("setup", SETUPS.values(), ids=SETUPS)
def test_two_checkouts_are_refused_whatever_the_agents_do(setup: str, cli: Cli):
    for root in ("old", "new"):
        cli.write(f"{root}/atx_shared.py", "ANSWER = 'good'")
        write_agents(cli, f"{root}/bots/agent.py", setup, bot=repr(root), other=repr(f"{root}-2"))
    refused(cli, "old/bots/agent.py:bot", "new/bots/agent.py:other")
    assert_nothing_loaded(cli)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("old/agent.py", "new/agent.py", id="side by side"),
        pytest.param("base/agent.py", "agent.py", id="old inside new"),
        pytest.param("agent.py", "base/agent.py", id="new inside old"),
        pytest.param("old/agent.py", "new/bot.py", id="renamed file"),
        pytest.param("agent.py", "bots/bot.py", id="subdirectory, renamed file"),
        pytest.param("old/bots/agent.py", "new/robots/agent.py", id="renamed folder"),
        pytest.param("bots/v1/agent.py", "bots/v2/agent.py", id="two folders of one project"),
        pytest.param("{cwd}/old/agent.py", "./new/agent.py", id="absolute and relative"),
        pytest.param("old.bots.agent", "new.bots.agent", id="modules"),
        pytest.param("old.bots.agent", "new.robots.bot", id="modules, renamed"),
        pytest.param("old/bots/agent.py", "new.bots.agent", id="file and module"),
        pytest.param("agent", "bots.agent", id="module and module of a package"),
    ],
)
def test_agents_from_two_directories_are_refused(old: str, new: str, cli: Cli):
    old, new = old.format(cwd=cli.cwd), new.format(cwd=cli.cwd)
    for name, reference in (("one", old), ("two", new)):
        file = reference if reference.endswith(".py") else f"{reference.replace('.', '/')}.py"
        write_agents(cli, file, **{name: "'good'"})
    refused(cli, f"{old}:one", f"{new}:two")
    assert_nothing_loaded(cli)


def test_refused_before_a_package_is_executed(cli: Cli):
    for root in ("old", "new"):
        write_agents(cli, f"{root}/bots/agent.py", **{root: "'good'"})
        for package in (root, f"{root}/bots"):
            cli.write(f"{package}/__init__.py", TOP)
    refused(cli, "old.bots.agent:old", "new.bots.agent:new")
    assert_nothing_loaded(cli)


@pytest.mark.parametrize("here", ["old", "new"])
@pytest.mark.parametrize("module", [False, True], ids=["file", "module"])
def test_refused_when_the_current_directory_is_one_checkout(
    here: str, module: bool, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    for root in ("old", "new"):
        write_agents(cli, f"{root}/agent.py", **{root: "'good'"})
    references = {root: f"../{root}/agent.py:{root}" for root in ("old", "new")}
    references[here] = f"agent{'' if module else '.py'}:{here}"
    monkeypatch.chdir(cli.cwd / here)
    refused(cli, references["old"], references["new"])
    assert_nothing_loaded(cli)


@pytest.mark.parametrize("folder", ["old", "new"])
def test_refused_when_a_module_is_found_through_the_path(
    folder: str, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    for root in ("old", "new"):
        write_agents(cli, f"{root}/agent.py", **{root: "'good'"})
    references = {root: f"{root}/agent.py:{root}" for root in ("old", "new")}
    references[folder] = f"agent:{folder}"
    monkeypatch.syspath_prepend(str(cli.cwd / folder))
    refused(cli, references["old"], references["new"])
    assert_nothing_loaded(cli)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("bots/first.py", "bots/second.py"),
        ("bots.first", "bots.second"),
        ("bots/first.py", "bots.second"),
        ("bots.first", "bots/second.py"),
        ("linked/first.py", "bots/second.py"),
    ],
)
def test_two_files_of_one_directory_are_refused(first: str, second: str, cli: Cli):
    cli.write("bots/__init__.py", TOP)
    (cli.cwd / "linked").symlink_to(cli.cwd / "bots")
    for name in ("first", "second"):
        write_agents(cli, f"bots/{name}.py", **{name: "'good'"})
    done = refused(cli, f"{first}:first", f"{second}:second", says="one file")
    assert "#24" in done.err
    assert squash(TWO_CHECKOUTS) not in squash(done.err)
    assert_nothing_loaded(cli)


# A module name in the config starts at the config's directory, one in a flag here.


def test_refused_when_one_reference_means_two_files(cli: Cli):
    write_agents(cli, "agent.py", bot="'good'")
    write_agents(cli, "conf/agent.py", bot="'good'")
    config = cli.write("conf/agenttrial.yaml", "old: agent:bot\nsuite: ../tests.yaml\n")
    cli.refused("run", "--config", config, "--new", "agent:bot", says=(TWO_CHECKOUTS,))
    assert_nothing_loaded(cli)


@pytest.mark.parametrize("flag", ["old", "new"])
def test_module_of_the_config_is_not_found_from_here(flag: str, cli: Cli):
    write_agents(cli, "sub/agent.py", old="'good'", new="'good'")
    other = "new" if flag == "old" else "old"
    text = f"{other}: agent:{other}\nsuite: ../tests.yaml\n"
    config = cli.write("sub/agenttrial.yaml", text)
    done = cli.refused("run", "--config", config, f"--{flag}", f"agent:{flag}", says=("agent",))
    assert re.search(r"import|found|no module", done.err, re.IGNORECASE)
    assert "#24" not in done.err
    assert_nothing_loaded(cli)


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


class Finder:
    """Knows modules that are in no directory, and counts how often they are executed."""

    def __init__(self) -> None:
        self.executed = 0
        self.files: dict[str, Path | None] = {"atx_hidden": None}  # each module's __file__

    def find_spec(self, name: str, path: object, target: object = None) -> ModuleSpec | None:
        return spec_from_loader(name, self) if name in self.files else None  # type: ignore[arg-type]

    def create_module(self, spec: ModuleSpec) -> None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        self.executed += 1
        if file := self.files[module.__name__]:
            module.__file__ = str(file)
        source = "import agenttrial\n"
        for name, answer in (("old", "good"), ("new", "BROKEN")):
            source += f"@agenttrial.agent(version={name!r})\n"
            source += f"def {name}(messages): return {answer!r}\n"
        exec(source, module.__dict__)


@pytest.fixture
def finder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Finder]:
    found = Finder()
    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, found])
    yield found
    for name in found.files:
        sys.modules.pop(name, None)


def test_module_that_only_a_finder_knows(finder: Finder, cli: Cli):
    assert_right_verdict(compare(cli, "atx_hidden:old", "atx_hidden:new"))
    assert finder.executed == 1


def test_finder_module_named_from_two_directories_is_refused(finder: Finder, cli: Cli):
    # What the name means could depend on the directory, and can't be looked up.
    config = cli.write("sub/agenttrial.yaml", "old: atx_hidden:old\nsuite: ../tests.yaml\n")
    cli.refused("run", "--config", config, "--new", "atx_hidden:new", says=("#24",))
    assert finder.executed == 0


def test_two_finder_modules_are_refused(finder: Finder, cli: Cli):
    finder.files = {name: cli.write(f"hidden/{name}.py", "") for name in ("atx_one", "atx_two")}
    refused(cli, "atx_one:old", "atx_two:new", says="#24")
    assert not (cli.cwd / ".agenttrial").exists()


@pytest.mark.parametrize(
    ("old", "new"),
    [("atx_hidden", "agent.py"), ("agent.py", "atx_hidden"), ("atx_hidden", "agent")],
)
def test_finder_module_without_a_file_against_a_file_is_refused(
    old: str, new: str, finder: Finder, cli: Cli
):
    write_agents(cli, "agent.py", old="'good'", new="'good'")
    refused(cli, f"{old}:old", f"{new}:new", says="#24")
    assert not (cli.cwd / ".agenttrial").exists()


@pytest.mark.parametrize(
    ("old", "new"),
    [("old/agent.py", "new/agent.py"), ("old.agent", "new.agent"), ("old/agent.py", "new.agent")],
)
def test_hard_links_in_two_directories_are_refused(old: str, new: str, cli: Cli):
    # Two checkouts can share the file that didn't change, but not what it imports.
    write_agents(cli, "old/agent.py", old="'good'", new="'good'")
    (cli.cwd / "new").mkdir()
    try:
        os.link(cli.cwd / "old/agent.py", cli.cwd / "new/agent.py")
    except OSError:
        pytest.skip("no hard links here")
    refused(cli, f"{old}:old", f"{new}:new")
    assert_nothing_loaded(cli)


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
    assert_right_verdict(compare(cli, f"{other}:old", "bots/agent.py:new"))


def test_refused_when_a_link_leads_to_another_directory(cli: Cli):
    write_agents(cli, "old.py", old="'good'")
    write_agents(cli, "elsewhere/new.py", new="'good'")
    (cli.cwd / "new.py").symlink_to(cli.cwd / "elsewhere/new.py")
    refused(cli, "old.py:old", "new.py:new")
    assert_nothing_loaded(cli)


@pytest.mark.parametrize("folder", ["old", "new", "."])
def test_refused_with_a_checkout_in_pythonpath(folder: str, cli: Cli):
    """End to end, in a process of its own: the agents share a module and a folder was renamed."""
    for root, bots in (("old", "bots"), ("new", "robots")):
        cli.write(f"{root}/atx_shared.py", f"ANSWER = {root!r}")
        setup = "from atx_shared import ANSWER"
        write_agents(cli, f"{root}/{bots}/agent.py", setup, **{root: "ANSWER"})
    done = subprocess.run(
        [
            *(sys.executable, "-P", "-c", "from agenttrial.cli import app; app()", "run"),
            *("--old", "old/bots/agent.py:old", "--new", "new/robots/agent.py:new"),
        ],
        cwd=cli.cwd,
        env={**os.environ, "PYTHONPATH": str(cli.cwd / folder), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 2, done
    assert done.stdout.strip() == ""
    assert squash(TWO_CHECKOUTS) in squash(done.stderr), done.stderr
    assert_nothing_loaded(cli)


@pytest.mark.parametrize("side", ["old", "new"])
@pytest.mark.parametrize(
    ("reference", "says"),
    [
        ("other/nowhere.py:bot", "nowhere.py"),
        ("other.nowhere:bot", "nowhere"),
        ("other/agent.py", "expected path/to/file.py:attr"),
    ],
    ids=["no such file", "no such module", "no name"],
)
def test_bad_reference_elsewhere_keeps_its_message(reference: str, says: str, side: str, cli: Cli):
    write_agents(cli, "here/agent.py", bot="'good'")
    write_agents(cli, "other/agent.py", bot="'good'")
    good = {"old": "here/agent.py:bot", "new": "here/agent.py:bot", side: reference}
    done = refused(cli, good["old"], good["new"], says=says)
    assert "#24" not in done.err


# One file


@both_ways
def test_two_prompts_in_one_file(old: str, new: str, cli: Cli):
    setup = f"PROMPTS = {{'v1': {old!r}, 'v2': {new!r}}}"
    write_agents(cli, "bots/agent.py", setup, old="PROMPTS['v1']", new="PROMPTS['v2']")
    assert_right_verdict(compare(cli, "bots/agent.py:old", "bots/agent.py:new"), old, new)


@pytest.mark.parametrize("prompts", ["from .prompts", "from bots.{}.prompts"])
@both_ways
def test_one_file_imports_both_versions(old: str, new: str, prompts: str, cli: Cli):
    # The way out for bots/v1/agent.py and bots/v2/agent.py, which are refused.
    for version, answer in (("v1", old), ("v2", new)):
        cli.write(f"bots/{version}/prompts.py", f"ANSWER = {answer!r}")
        setup = f"{prompts.format(version)} import ANSWER"
        write_agents(cli, f"bots/{version}/agent.py", setup, **{version: "ANSWER"})
    cli.write("agent.py", "from bots.v1.agent import v1\nfrom bots.v2.agent import v2\n")
    assert_right_verdict(compare(cli, "agent.py:v1", "agent.py:v2"), old, new)


# The agents' modules stay loaded during the runs. Name: (setup, answer).

LATE = {
    "forward reference": (
        """\
from pydantic import BaseModel
class Out(BaseModel):
    item: 'Item'
class Item(BaseModel):
    word: str
""",
        "Out(item={'word': 'good'}).item.word",
    ),
    "get_type_hints": (
        """\
from typing import get_type_hints
class Out:
    word: Word
class Word(str):
    pass
""",
        "get_type_hints(Out)['word']('good')",
    ),
    "TypeAdapter": (
        """\
from dataclasses import dataclass
from pydantic import TypeAdapter
@dataclass
class Out:
    item: Item
@dataclass
class Item:
    word: str
""",
        "TypeAdapter(Out).validate_python({'item': {'word': 'good'}}).item.word",
    ),
    "pickle": (
        "import pickle\nclass Word(str):\n    pass",
        "pickle.loads(pickle.dumps(Word('good')))",
    ),
    "pickle a sibling's class": (
        "import pickle\nfrom atx_sibling import Word",
        "pickle.loads(pickle.dumps(Word('good')))",
    ),
    "dataclass": (
        """\
import dataclasses
import typing
def make():
    @dataclasses.dataclass
    class Late:
        kind: typing.ClassVar[str] = 'late'
        word: str = 'good'
    return Late()
""",
        "dataclasses.replace(make()).word",
    ),
    "sibling imported in the agent": (
        "def late():\n    from atx_sibling import Word\n    return Word('good')",
        "late()",
    ),
}
POSTPONED = ("get_type_hints", "TypeAdapter", "dataclass")


@pytest.mark.parametrize("file", ["agent.py", "my-bot.2.py"])
@pytest.mark.parametrize("name", LATE)
def test_modules_stay_usable_during_the_runs(name: str, file: str, cli: Cli):
    cli.write("atx_sibling.py", "class Word(str):\n    pass")
    setup, answer = LATE[name]
    top = "from __future__ import annotations" if name in POSTPONED else ""
    write_agents(cli, file, setup, top=top, old=answer, new=answer)
    assert_both_good(compare(cli, f"{file}:old", f"{file}:new"), cli)


def test_package_module_imports_a_sibling_during_the_runs(cli: Cli):
    cli.write("bots/atx_sibling.py", "WORD = 'good'")
    inside = "from .atx_sibling import WORD"
    write_agents(cli, "bots/agent.py", inside=inside, first="WORD", second="WORD")
    assert_both_good(compare(cli, "bots.agent:first", "bots.agent:second"), cli)


# One file may change sys.path, the current directory and the environment


def add(folder: str) -> str:
    return f"sys.path.insert(0, str(HERE / {folder!r}))"


def go(folder: str) -> str:
    return f"os.chdir(HERE / {folder!r})"


@both_ways
def test_one_file_may_add_two_checkouts_to_the_path(old: str, new: str, cli: Cli):
    for name, answer in (("one", old), ("two", new)):
        cli.write(f"checkout-{name}/atx_{name}.py", f"ANSWER = {answer!r}")
    setup = f"{add('checkout-one')}\n{add('checkout-two')}\nimport atx_one, atx_two"
    write_agents(cli, "agent.py", setup, one="atx_one.ANSWER", two="atx_two.ANSWER")
    assert_right_verdict(compare(cli, "agent.py:one", "agent.py:two"), old, new)


@pytest.mark.parametrize("change", [go("a"), "os.chdir('a')"], ids=["absolute", "relative"])
def test_one_file_may_change_the_current_directory(change: str, cli: Cli):
    cli.write("a/word.txt", "good")
    answer = "open('word.txt').read()"
    write_agents(cli, "agent.py", change, old=answer, new=answer)
    assert_both_good(compare(cli, "agent.py:old", "agent.py:new"), cli)


KEY = "sk-ant-test-FAKE-old-1234567890"
OTHER_KEY = "sk-ant-test-FAKE-new-0987654321"
# Like python-dotenv's load_dotenv(): a variable that exists already is kept.
LOAD_DOTENV = """\
for line in (HERE / '.env').read_text().split():
    os.environ.setdefault(*line.split('=', 1))"""


def put(value: str, name: str = "ATX_MODE") -> str:
    return f"os.environ[{name!r}] = {value!r}"


@pytest.fixture
def env_cli(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> Cli:
    """`cli` without any of our variables, before and after the test."""
    for name in ("MODE", "MODEL", "REGION", "API_KEY", "OTHER_API_KEY"):
        monkeypatch.setenv(f"ATX_{name}", "")  # deleting alone would not clean up a new variable
        monkeypatch.delenv(f"ATX_{name}")
    return cli


def test_environment_may_change_during_the_runs(env_cli: Cli):
    answer = "os.environ['ATX_MODE']"
    write_agents(env_cli, "agent.py", inside=put("good"), old=answer, new=answer)
    before = dict(os.environ)
    assert_both_good(compare(env_cli, "agent.py:old", "agent.py:new"), env_cli)
    assert dict(os.environ) == before


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("agent.py", "agent.py"),
        ("agent", "agent"),
        ("agent.py", "agent"),
        ("agent", "agent.py"),
        ("link.py", "agent.py"),
        ("linked/agent.py", "agent"),
    ],
)
def test_one_file_may_change_the_environment(
    old: str, new: str, env_cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    cli = env_cli
    monkeypatch.setenv("ATX_REGION", "start")
    change = f"{put('good')}\ndel os.environ['ATX_REGION']"
    answer = "os.environ['ATX_MODE'] + os.environ.get('ATX_REGION', '')"
    write_agents(cli, "agent.py", change, one=answer, two=answer)
    (cli.cwd / "link.py").symlink_to(cli.cwd / "agent.py")
    (cli.cwd / "linked").symlink_to(cli.cwd)
    before = dict(os.environ)
    assert_both_good(compare(cli, f"{old}:one", f"{new}:two"), cli)
    assert lines_of(cli.cwd / "loads.log") == 1
    assert dict(os.environ) == before


def test_one_file_may_import_agents_that_change_the_environment(env_cli: Cli):
    for name, value in (("one", "good"), ("two", "too late")):
        setup = f"os.environ.setdefault('ATX_MODE', {value!r})"
        write_agents(env_cli, f"bots/{name}.py", setup, **{name: "os.environ['ATX_MODE']"})
    env_cli.write("agent.py", "from bots.one import one\nfrom bots.two import two\n")
    before = dict(os.environ)
    assert_both_good(compare(env_cli, "agent.py:one", "agent.py:two"), env_cli)
    assert dict(os.environ) == before


def test_key_from_a_dotenv_file_is_there_during_the_runs(env_cli: Cli):
    env_cli.write(".env", f"ATX_API_KEY={KEY}\n")
    # `environ` was imported while loading, and a child process sees the real environment.
    child = "import os; print(os.environ.get('ATX_API_KEY'))"
    inside = (
        "import subprocess; child = subprocess.run("
        f"[sys.executable, '-I', '-S', '-c', {child!r}], capture_output=True, text=True).stdout"
    )
    answer = f"'good' if environ.get('ATX_API_KEY') == child.strip() == {KEY!r} else 'bad'"
    setup = f"from os import environ\n{LOAD_DOTENV}"
    write_agents(env_cli, "agent.py", setup, inside=inside, old=answer, new=answer)
    assert_both_good(compare(env_cli, "agent.py:old", "agent.py:new"), env_cli)


def test_keys_of_both_agents_are_hidden_in_the_report(env_cli: Cli):
    env_cli.write(".env", f"ATX_API_KEY={KEY}\nATX_OTHER_API_KEY={OTHER_KEY}\n")
    leak = "' '.join(v for k, v in os.environ.items() if k.startswith('ATX_'))"
    inside = f"agenttrial.tool(lambda: None, name={leak})()"
    write_agents(env_cli, "agent.py", LOAD_DOTENV, inside=inside, old=leak, new=leak)
    done = compare(
        env_cli, "agent.py:old", "agent.py:new", "--details", "--json", "report.json", runs=1
    )
    report = (env_cli.cwd / "report.json").read_text(encoding="utf-8")
    assert "[redacted]" in report
    for text in (done.out, done.err, report):
        assert KEY not in text
        assert OTHER_KEY not in text


def test_key_in_an_import_error_is_not_printed(env_cli: Cli):
    # Our messages hide the keys in the environment. This one is gone from it again.
    fails = (
        f"{put(KEY, 'ATX_API_KEY')}\nraise RuntimeError(f'refused {{os.environ[\"ATX_API_KEY\"]}}')"
    )
    write_agents(env_cli, "agent.py", fails, old="'good'", new="'good'")
    done = refused(env_cli, "agent.py:old", "agent.py:new", says="RuntimeError: refused")
    assert KEY not in done.err


# Afterwards


@pytest.mark.parametrize(
    ("setup", "inside", "args", "code"),
    [
        pytest.param("", "pass", (), 0, id="fine"),
        pytest.param("", "CHANGE", (), 0, id="changed during the runs"),
        pytest.param("", "raise RuntimeError('down')", (), 0, id="agents crash"),
        pytest.param("raise RuntimeError('down')", "pass", (), 2, id="file fails"),
        pytest.param("raise SystemExit(0)", "pass", (), 2, id="file exits"),
        pytest.param("raise KeyboardInterrupt", "pass", (), 130, id="interrupted"),
        pytest.param("", "pass", ("--new", "agent.py:nope"), 2, id="no such agent"),
        pytest.param("", "pass", ("--new", "agent.py:old"), 2, id="equal versions"),
        pytest.param("", "pass", ("--new", "agents.py:new"), 2, id="two files"),
        pytest.param("", "pass", ("--out-dir", "tests.yaml"), 2, id="cannot save"),
    ],
)
def test_process_is_left_as_it_was(
    setup: str,
    inside: str,
    args: tuple[str, ...],
    code: int,
    env_cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
):
    cli = env_cli
    monkeypatch.setenv("ATX_REGION", "start")
    monkeypatch.setenv("ATX_MODEL", "start")
    for folder in ("a", "b"):
        (cli.cwd / folder).mkdir()
    env = f"{put('a')}; {put('a', 'ATX_REGION')}; os.environ.pop('ATX_MODEL', None)"
    inside = inside.replace("CHANGE", f"{env}; {add('b')}; {go('b')}")
    loading = f"{env}\n{add('lib')}\n{go('a')}\n{setup}"
    write_agents(cli, "agent.py", loading, inside=inside, old="'good'", new="'good'")
    environ, before = os.environ, dict(os.environ)
    path, cwd = list(sys.path), os.getcwd()
    few = ("--fail-on", "REGRESSION")  # one run is too little data, which fails by default
    done = compare(cli, "agent.py:old", "agent.py:new", *few, *args, runs=1)
    assert done.code == code, done
    assert os.environ is environ
    assert dict(os.environ) == before
    assert sys.path == path
    assert os.getcwd() == cwd
