"""Acceptance tests for spec 008, rule 1: finding the old and the new agent.

Both must come from one directory: comparing two checkouts is refused until each version runs
in a process of its own (#24).
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_cli_run import (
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


def write_two(
    cli: Cli, old: str = "", new: str = "", *, answer: str = "'good'", inside: str = "pass"
) -> tuple[str, str]:
    """old.py and new.py in one directory, which run this code while they load."""
    write_agents(cli, "old.py", old, inside=inside, old=answer)
    write_agents(cli, "new.py", new, inside=inside, new=answer)
    return "old.py:old", "new.py:new"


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
    """Two equivalent agents: no error, no warning and nothing that looks like a change."""
    assert done.code == 0, done
    assert replies(cli, done.out) == ({"good"}, {"good"})
    assert row(done.out, "hard").startswith("hard RUN_MORE 6/6 6/6 0 pts")
    assert done.err == ""


# Two checkouts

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


def test_refused_when_one_reference_means_two_files(cli: Cli):
    # A module name in the config starts at the config's directory, one in a flag here.
    write_agents(cli, "agent.py", bot="'good'")
    write_agents(cli, "conf/agent.py", bot="'good'")
    config = cli.write("conf/agenttrial.yaml", "old: agent:bot\nsuite: ../tests.yaml\n")
    cli.refused("run", "--config", config, "--new", "agent:bot", says=(TWO_CHECKOUTS,))
    assert_nothing_loaded(cli)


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


# One project


@both_ways
def test_two_prompts_in_one_file(old: str, new: str, cli: Cli):
    setup = f"PROMPTS = {{'v1': {old!r}, 'v2': {new!r}}}"
    write_agents(cli, "bots/agent.py", setup, old="PROMPTS['v1']", new="PROMPTS['v2']")
    assert_right_verdict(compare(cli, "bots/agent.py:old", "bots/agent.py:new"), old, new)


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
@both_ways
def test_two_files_share_a_sibling(old: str, new: str, first: str, second: str, cli: Cli):
    cli.write("bots/__init__.py", "")
    cli.write("bots/atx_common.py", f"PROMPTS = {{'first': {old!r}, 'second': {new!r}}}")
    (cli.cwd / "linked").symlink_to(cli.cwd / "bots")
    for name, reference in (("first", first), ("second", second)):
        package = "" if reference.endswith(".py") else "bots."
        setup = f"from {package}atx_common import PROMPTS"
        write_agents(cli, f"bots/{name}.py", setup, **{name: f"PROMPTS[{name!r}]"})
    assert_right_verdict(compare(cli, f"{first}:first", f"{second}:second"), old, new)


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


@pytest.mark.parametrize("files", ["one file", "two files", "odd names"])
@pytest.mark.parametrize("name", LATE)
def test_modules_stay_usable_during_the_runs(name: str, files: str, cli: Cli):
    cli.write("atx_sibling.py", "class Word(str):\n    pass")
    setup, answer = LATE[name]
    top = "from __future__ import annotations" if name in POSTPONED else ""
    if files == "one file":
        write_agents(cli, "agent.py", setup, top=top, old=answer, new=answer)
        old = new = "agent.py"
    else:
        old, new = ("old.py", "new.py") if files == "two files" else ("my-bot.py", "my-bot.2.py")
        write_agents(cli, old, setup, top=top, old=answer)
        write_agents(cli, new, setup, top=top, new=answer)
    assert_both_good(compare(cli, f"{old}:old", f"{new}:new"), cli)


def test_package_module_imports_a_sibling_during_the_runs(cli: Cli):
    cli.write("bots/atx_sibling.py", "WORD = 'good'")
    inside = "from .atx_sibling import WORD"
    write_agents(cli, "bots/first.py", inside=inside, first="WORD")
    write_agents(cli, "bots/second.py", inside=inside, second="WORD")
    assert_both_good(compare(cli, "bots.first:first", "bots.second:second"), cli)


# sys.path: two files of one directory can still lead to two checkouts


def add(folder: str, how: str = "insert(0, {})") -> str:
    return f"sys.path.{how.format(f'str(HERE / {folder!r})')}"


@pytest.mark.parametrize("how", ["insert(0, {})", "append({})"], ids=["front", "append"])
@pytest.mark.parametrize("late", [False, True], ids=["while loading", "during the runs"])
def test_paths_to_two_checkouts_are_refused(how: str, late: bool, cli: Cli):
    use = "from atx_shared import ANSWER"
    references = []
    for name in ("old", "new"):
        cli.write(f"{name}/atx_shared.py", f"ANSWER = {name!r}")
        setup = add(f"../{name}", how) + ("" if late else f"\n{use}")
        inside = use if late else "pass"
        write_agents(cli, f"bots/{name}.py", setup, inside=inside, **{name: "ANSWER"})
        references.append(f"bots/{name}.py:{name}")
    refused(cli, references[0], references[1])


GUARDED = "if str(HERE / 'lib') not in sys.path:\n    " + add("lib")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (add("lib"), add("lib")),
        (add("lib"), add("lib/../lib")),
        (GUARDED, GUARDED),
    ],
    ids=["same", "spelled differently", "only if missing"],
)
def test_same_addition_to_the_path_is_fine(old: str, new: str, cli: Cli):
    cli.write("lib/atx_words.py", "WORD = 'good'")
    use = "\nfrom atx_words import WORD"
    assert_both_good(compare(cli, *write_two(cli, old + use, new + use, answer="WORD")), cli)


def one_adds(cli: Cli, folder: str, side: str) -> tuple[str, str]:
    """bots/old.py and bots/new.py, of which only one adds this folder to sys.path."""
    for name in ("old", "new"):
        setup = add(folder) if name == side else ""
        write_agents(cli, f"bots/{name}.py", setup, **{name: "'good'"})
    return "bots/old.py:old", "bots/new.py:new"


@pytest.mark.parametrize("side", ["old", "new"])
def test_path_to_a_checkout_added_by_only_one_is_refused(side: str, cli: Cli):
    cli.write("old/atx_shared.py", "")
    refused(cli, *one_adds(cli, "../old", side))


@pytest.mark.parametrize("side", ["old", "new"])
@pytest.mark.parametrize(
    "folder",
    [".", "..", "../..", "../.venv/lib/site-packages"],
    ids=["own directory", "project root", "above the project", "installed packages"],
)
def test_harmless_path_added_by_only_one_is_fine(folder: str, side: str, cli: Cli):
    cli.write(".venv/lib/site-packages/atx_installed.py", "")
    assert_both_good(compare(cli, *one_adds(cli, folder, side)), cli)


# The current directory


def go(folder: str) -> str:
    return f"os.chdir(HERE / {folder!r})"


@pytest.mark.parametrize(
    ("old", "new"),
    [(go("a"), go("b")), (go("a"), ""), ("", go("a"))],
    ids=["both", "only old", "only new"],
)
def test_different_current_directories_are_refused(old: str, new: str, cli: Cli):
    for name in ("a", "b"):
        cli.write(f"{name}/word.txt", name)
    references = write_two(cli, old, new, answer="open('word.txt').read()")
    done = refused(cli, *references, says="current director")  # or "directories"
    assert "#24" not in done.err  # it is something else, with another way out


@pytest.mark.parametrize("change", [go("a"), "os.chdir('a')"], ids=["absolute", "relative"])
@pytest.mark.parametrize("files", ["one file", "two files"])
def test_same_current_directory_is_fine(files: str, change: str, cli: Cli):
    cli.write("a/word.txt", "good")
    answer = "open('word.txt').read()"
    if files == "one file":
        write_agents(cli, "agent.py", change, old=answer, new=answer)
        references = ("agent.py:old", "agent.py:new")
    else:
        references = write_two(cli, change, change, answer=answer)
    assert_both_good(compare(cli, *references), cli)


# Environment variables. Two files may share a config.py, which Python runs only once, so neither
# may change the environment while it loads. One file is plain Python.

KEY = "sk-ant-test-FAKE-old-1234567890"
OTHER_KEY = "sk-ant-test-FAKE-new-0987654321"
# Like python-dotenv's load_dotenv(): a variable that exists already is kept.
LOAD_DOTENV = """\
for line in (HERE / '.env').read_text().split():
    os.environ.setdefault(*line.split('=', 1))"""
SETDEFAULT = "os.environ.setdefault('ATX_MODE', 'a-value')"
DELETE = "os.environ.pop('ATX_MODE', None)"


def put(value: str, name: str = "ATX_MODE") -> str:
    return f"os.environ[{name!r}] = {value!r}"


@pytest.fixture
def env_cli(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> Cli:
    """`cli` without any of our variables, before and after the test."""
    for name in ("MODE", "MODEL", "REGION", "SAME", "API_KEY", "OTHER_API_KEY"):
        monkeypatch.setenv(f"ATX_{name}", "")  # deleting alone would not clean up a new variable
        monkeypatch.delenv(f"ATX_{name}")
    return cli


def saved_text(cli: Cli) -> str:
    files = [file for file in (cli.cwd / "runs").rglob("*") if file.is_file()]
    assert files
    return "\n".join(file.read_text(encoding="utf-8") for file in files)


@pytest.mark.parametrize(
    ("start", "old", "new"),
    [
        pytest.param(None, put("a-value"), "", id="only old sets"),
        pytest.param(None, "", put("a-value"), id="only new sets"),
        pytest.param("start-value", put("a-value"), "", id="only old changes"),
        pytest.param("start-value", "", put("a-value"), id="only new changes"),
        pytest.param("start-value", DELETE, "", id="only old deletes"),
        pytest.param("start-value", "", DELETE, id="only new deletes"),
        pytest.param(None, put(""), "", id="empty is not missing"),
        pytest.param(None, put("a-value"), put("b-value"), id="set differently"),
        pytest.param(None, put("a-value"), put("a-value"), id="set alike"),
        pytest.param("start-value", put("a-value"), put("a-value"), id="changed alike"),
        pytest.param("start-value", DELETE, DELETE, id="deleted alike"),
        pytest.param("start-value", DELETE, put("start-value"), id="new undoes it"),
        pytest.param(None, SETDEFAULT, SETDEFAULT, id="setdefault"),
        pytest.param(None, LOAD_DOTENV, LOAD_DOTENV, id="dotenv"),
        pytest.param(None, "import atx_config", "import atx_config", id="shared sibling"),
    ],
)
def test_two_files_may_not_change_the_environment(
    start: str | None, old: str, new: str, env_cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    if start is not None:
        monkeypatch.setenv("ATX_MODE", start)
    env_cli.write(".env", "ATX_MODE=a-value\n")
    env_cli.write("atx_config.py", f"import os\n{SETDEFAULT}")
    before = dict(os.environ)
    done = refused(env_cli, *write_two(env_cli, old, new), says="one file")
    assert "ATX_MODE" in done.err
    assert "-value" not in done.err
    assert dict(os.environ) == before


@pytest.mark.parametrize("flags", [(), ("--quiet", "--json", "-")], ids=["plain", "quiet json"])
def test_refusal_names_every_changed_variable_but_no_value(
    flags: tuple[str, ...], env_cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ATX_SAME", "same-value")
    same = put("same-value", "ATX_SAME")
    old = [same, put("a-value"), put("a-value", "ATX_REGION"), put(KEY, "ATX_API_KEY")]
    new = [same, put("b-value"), put("b-value", "ATX_MODEL"), put(OTHER_KEY, "ATX_API_KEY")]
    references = write_two(env_cli, "\n".join(old), "\n".join(new))
    names = ("ATX_MODE", "ATX_REGION", "ATX_MODEL", "ATX_API_KEY")
    done = env_cli.refused(
        "run", "--old", references[0], "--new", references[1], *flags, says=names
    )
    for text in ("ATX_SAME", "-value", KEY, OTHER_KEY):
        assert text not in done.err


@pytest.mark.parametrize("setup", [put("good"), SETDEFAULT, LOAD_DOTENV, "import atx_config"])
def test_two_files_may_set_what_is_set_already(
    setup: str, env_cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    # The way out for a .env file: export its variables before the command.
    monkeypatch.setenv("ATX_MODE", "good")
    env_cli.write(".env", "ATX_MODE=a-value\n")
    env_cli.write("atx_config.py", f"import os\n{SETDEFAULT}")
    references = write_two(env_cli, setup, setup, answer="os.environ['ATX_MODE']")
    assert_both_good(compare(env_cli, *references), env_cli)


@pytest.mark.parametrize("files", ["one file", "two files"])
def test_environment_may_change_during_the_runs(files: str, env_cli: Cli):
    inside, answer = put("good"), "os.environ['ATX_MODE']"
    if files == "one file":
        write_agents(env_cli, "agent.py", inside=inside, old=answer, new=answer)
        references = ("agent.py:old", "agent.py:new")
    else:
        references = write_two(env_cli, inside=inside, answer=answer)
    before = dict(os.environ)
    assert_both_good(compare(env_cli, *references), env_cli)
    assert dict(os.environ) == before


@pytest.mark.parametrize(
    ("old", "new"),
    [("agent.py", "agent.py"), ("agent", "agent"), ("agent.py", "agent"), ("agent", "agent.py")],
)
def test_one_file_may_change_the_environment(
    old: str, new: str, env_cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    cli = env_cli
    monkeypatch.setenv("ATX_REGION", "start")
    change = f"{put('good')}\ndel os.environ['ATX_REGION']"
    answer = "os.environ['ATX_MODE'] + os.environ.get('ATX_REGION', '')"
    write_agents(cli, "agent.py", change, one=answer, two=answer)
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


@pytest.mark.parametrize("side", ["old", "new"])
def test_key_in_an_import_error_is_not_printed(side: str, env_cli: Cli):
    # Our messages hide the keys in the environment. This one is gone from it again.
    fails = (
        f"{put(KEY, 'ATX_API_KEY')}\nraise RuntimeError(f'refused {{os.environ[\"ATX_API_KEY\"]}}')"
    )
    references = write_two(env_cli, *((fails, "") if side == "old" else ("", fails)))
    done = refused(env_cli, *references, says="RuntimeError: refused")
    assert KEY not in done.err


# Afterwards


@pytest.mark.parametrize(
    ("old", "new", "inside", "args", "code"),
    [
        pytest.param("", "", "pass", (), 0, id="fine"),
        pytest.param("", "", "CHANGE", (), 0, id="changed during the runs"),
        pytest.param("", "", "raise RuntimeError('down')", (), 0, id="agents crash"),
        pytest.param("ENV\nraise RuntimeError('down')", "", "pass", (), 2, id="old fails"),
        pytest.param("", "ENV\nraise RuntimeError('down')", "pass", (), 2, id="new fails"),
        pytest.param("", "ENV\nraise SystemExit(0)", "pass", (), 2, id="new exits"),
        pytest.param("", "ENV\nraise KeyboardInterrupt", "pass", (), 130, id="interrupted"),
        pytest.param("ENV", "", "pass", (), 2, id="old changes the environment"),
        pytest.param("", "ENV", "pass", (), 2, id="new changes the environment"),
        pytest.param("", "", "CHANGE", ("--old", "one.py:old", "--new", "one.py:new"), 0, id="one"),
        pytest.param("", "", "pass", ("--new", "new.py:nope"), 2, id="no such agent"),
        pytest.param("", "", "pass", ("--new", "old.py:old"), 2, id="equal versions"),
        pytest.param("", "", "pass", ("--new", "b/agent.py:bot"), 2, id="two checkouts"),
        pytest.param(add("a"), add("b"), "pass", (), 2, id="two checkouts in the path"),
        pytest.param("", go("b"), "pass", (), 2, id="two current directories"),
        pytest.param("", "", "pass", ("--out-dir", "tests.yaml"), 2, id="cannot save"),
    ],
)
def test_process_is_left_as_it_was(
    old: str,
    new: str,
    inside: str,
    args: tuple[str, ...],
    code: int,
    env_cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
):
    cli = env_cli
    monkeypatch.setenv("ATX_REGION", "start")
    monkeypatch.setenv("ATX_MODEL", "start")
    write_agents(cli, "b/agent.py", bot="'good'")
    cli.write("a/word.txt", "")
    env = f"{put('a')}; {put('a', 'ATX_REGION')}; os.environ.pop('ATX_MODEL', None)"
    inside = inside.replace("CHANGE", f"{env}; {add('b')}; {go('b')}")
    both = f"{add('lib')}\n{go('a')}\n"
    references = write_two(
        cli, both + old.replace("ENV", env), both + new.replace("ENV", env), inside=inside
    )
    write_agents(cli, "one.py", both + env, inside=inside, old="'good'", new="'good'")
    environ, before = os.environ, dict(os.environ)
    path, cwd = list(sys.path), os.getcwd()
    done = compare(cli, *references, *args, runs=1)
    assert done.code == code, done
    assert os.environ is environ
    assert dict(os.environ) == before
    assert sys.path == path
    assert os.getcwd() == cwd
