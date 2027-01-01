"""Acceptance tests for ADR-0003: each version in its own process gives the right verdict.

Every way in which two versions got mixed up inside one process is a test of the suite, once
with a new version that is worse and once with one that is better. So one command checks
them all, for one layout of the project.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from process_helpers import assert_no_root_above, bot, events, mark_root, suite, write_bots
from test_cli_run import DEMO, ROOT, Cli, isolated, row


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    for name in ("ATX_MODE", "ATX_DOTENV", "PYTHONPATH"):
        monkeypatch.setenv(name, "")  # deleting alone would not clean up a new variable
        monkeypatch.delenv(name)
    yield from isolated(tmp_path, monkeypatch)


# What each version answers when the new one is worse, and when it is better.
WORDS = {
    "old": {"worse": "good", "better": "BROKEN"},
    "new": {"worse": "BROKEN", "better": "good"},
}

# The modules of a version. Both versions have files of these names.
FILES = {
    "atx_words.py": "WORDS = {words}",
    "atx_late.py": "WORDS = {words}",
    "atx_shared/__init__.py": "",
    "atx_shared/prompt.py": "WORDS = {words}",
    "atx_space/deep/prompt.py": "WORDS = {words}",  # packages without __init__.py
    "atx_types.py": """\
from __future__ import annotations
from dataclasses import dataclass
from pydantic import BaseModel
class Out(BaseModel):
    item: Item
class Item(BaseModel):
    words: dict[str, str] = {words}
class Plain:
    item: Item
class Pickled:
    def __init__(self):
        self.words = {words}
class Checked:
    words = {words}
""",
    ".env": "ATX_DOTENV={json}",
    "prompts/s.txt": "{json}",
}

# Runs while the agent file is loaded, after the lines that change sys.path.
SETUP = """\
import colorsys, pickle, pluggy, typing  # the same standard library and packages for both
import atx_shared.prompt
import atx_space.deep.prompt
import atx_types
import llm
from atx_words import WORDS

llm.MODEL = WORDS  # both versions configure this module
os.environ.setdefault("ATX_MODE", json.dumps(WORDS))
# Like python-dotenv's load_dotenv(): a variable that exists already is kept.
os.environ.setdefault(*Path(WHERE, ".env").read_text().split("=", 1))
if CHDIR:
    os.chdir(Path(WHERE, "prompts"))
DATA = "s.txt" if CHDIR else "prompts/s.txt"


def late():
    import atx_late
    return atx_late.WORDS


def pickled():
    copy = pickle.loads(pickle.dumps(atx_types.Pickled()))
    assert type(copy) is atx_types.Pickled
    return copy.words


HOW = {
    "sibling": lambda: WORDS,
    "submodule": lambda: atx_shared.prompt.WORDS,
    "namespace_package": lambda: atx_space.deep.prompt.WORDS,
    "late_import": late,
    "shared_setting": lambda: llm.MODEL,
    "setdefault": lambda: json.loads(os.environ["ATX_MODE"]),
    "dotenv": lambda: json.loads(os.environ["ATX_DOTENV"]),
    "forward_reference": lambda: atx_types.Out(item={}).item.words,
    "get_type_hints": lambda: typing.get_type_hints(atx_types.Plain)["item"]().words,
    "pickle": pickled,
    "data_file": lambda: json.loads(open(DATA).read()),
}
"""
BODY = "how, _, way = text.rpartition('-')\nreturn HOW[how]()[way]"
HOW = [
    "sibling",
    "submodule",
    "namespace_package",
    "late_import",
    "shared_setting",
    "setdefault",
    "dotenv",
    "forward_reference",
    "get_type_hints",
    "pickle",
    "data_file",
]


@dataclass(frozen=True)
class Layout:
    old: str  # the agent's file
    new: str
    roots: tuple[str, ...]
    modules: tuple[str, str]  # the directories of each version's modules
    # Relative to the agent's file. The first line decides how it gets its modules.
    where: str = "."
    path: str = "sys.path.insert(0, WHERE)"
    chdir: bool = False
    by_module: bool = False
    pythonpath: str | None = None


CHECKOUTS = ("old", "new")
LAYOUTS = {
    "two checkouts": Layout("old/agent.py", "new/agent.py", CHECKOUTS, CHECKOUTS, path=""),
    "old inside new": Layout("base/agent.py", "agent.py", ("base", "."), ("base", "."), path=""),
    "new inside old": Layout("agent.py", "head/agent.py", (".", "head"), (".", "head"), path=""),
    "subdirectory": Layout("old/bots/agent.py", "new/bots/agent.py", CHECKOUTS, CHECKOUTS, ".."),
    "renamed folder and file": Layout(
        "old/bots/agent.py",
        "new/robots/robot.py",
        CHECKOUTS,
        CHECKOUTS,
        "..",
        "sys.path.append(WHERE)",
    ),
    "module references": Layout(
        "old/bots/agent.py", "new/bots/agent.py", CHECKOUTS, CHECKOUTS, "..", by_module=True
    ),
    "chdir": Layout("old/agent.py", "new/agent.py", CHECKOUTS, CHECKOUTS, path="", chdir=True),
    # A relative entry means another directory for each version.
    "relative PYTHONPATH": Layout(
        "old/bots/agent.py", "new/bots/agent.py", CHECKOUTS, CHECKOUTS, "..", "", pythonpath="."
    ),
    "two folders of a project": Layout(
        "bots/v1/agent.py",
        "bots/v2/agent.py",
        (".",),
        ("bots/v1", "bots/v2"),
        path="sys.path.append(str(HERE.parents[1]))",
    ),
}


def assert_own_processes(cli: Cli) -> None:
    """One process per version, for all its runs, and neither is the one of the command."""
    noted = events(cli)
    old, new = (set(noted.of("start", side).values("pid")) for side in ("old", "new"))
    assert (len(old), len(new)) == (1, 1)
    assert old != new
    assert os.getpid() not in old | new
    # Loaded once in each, and nowhere else.
    assert sorted(noted.of("load").values("pid")) == sorted(old | new)


def labels(out: str) -> dict[str, tuple[str, str, str]]:
    """Label, old and new passes of each test of `--json -`."""
    found = {}
    for test in json.loads(out)["tests"]:
        old, new = (test["scores"][side] for side in ("old", "new"))
        passes = (f"{side['passes']} pass, {side['errors']} crash" for side in (old, new))
        found[test["test_id"]] = (test["verdict"]["label"], *passes)
    return found


def compare_all(cli: Cli, references: list[str], how: list[str]) -> str:
    """Both directions for each way. Returns what was printed on stderr."""
    tests = {f"{one}-{way}": f"{one}-{way}" for one in how for way in ("worse", "better")}
    cli.write("tests.yaml", suite(5, **tests))
    cli.write("agenttrial.yaml", "correction: none")  # so that 5 runs are enough for many tests
    old, new = references
    done = cli("run", "--old", old, "--new", new, "--json", "-", code=1)
    good, bad = "5 pass, 0 crash", "0 pass, 0 crash"
    expected = {"worse": ("REGRESSION", good, bad), "better": ("IMPROVEMENT", bad, good)}
    assert labels(done.out) == {test: expected[test.rpartition("-")[2]] for test in tests}
    assert_own_processes(cli)
    return done.err


@pytest.mark.parametrize("name", LAYOUTS)
def test_versions_are_never_mixed_up(name: str, cli: Cli, monkeypatch: pytest.MonkeyPatch):
    layout = LAYOUTS[name]
    assert_no_root_above(cli)
    for root in layout.roots:
        mark_root(cli, root)
    two = len(layout.roots) == 2
    references = []
    for side, file, folder in zip(
        ("old", "new"), (layout.old, layout.new), layout.modules, strict=True
    ):
        for module, text in FILES.items():
            text = text.replace("{words}", repr(WORDS[side]))
            cli.write(f"{folder}/{module}", text.replace("{json}", json.dumps(WORDS[side])))
        # In one project, both versions use the same file.
        cli.write(f"{folder if two else '.'}/llm.py", "MODEL = None")
        where = f"WHERE = str(HERE / {layout.where!r})\nCHDIR = {layout.chdir}\n{layout.path}\n"
        write_bots(cli, file, bot(side, BODY, name="bot"), setup=where + SETUP, side=side)
        path = file.removesuffix(".py").replace("/", ".") if layout.by_module else file
        references.append(f"{path}:bot")
    if layout.pythonpath:
        monkeypatch.setenv("PYTHONPATH", layout.pythonpath)
    # With one root both start in the command's directory, so a relative file is shared.
    err = compare_all(cli, references, [one for one in HOW if two or one != "data_file"])
    assert len(err.splitlines()) == (1 if two else 0), err


ONE_PLACE = """\
import llm
WORDS = {words}
llm.MODEL = WORDS
os.environ.setdefault("ATX_MODE", json.dumps(WORDS))
"""
ONE_PLACE_BODY = """\
import llm
how, _, way = text.rpartition('-')
if how == "cache":  # the first one to ask decides
    return llm.CACHE.setdefault(way, MINE[way])
found = {"setting": lambda: llm.MODEL, "setdefault": lambda: json.loads(os.environ["ATX_MODE"])}
return found[how]()[way] if how in found else MINE[way]
"""


def test_two_files_of_one_folder(cli: Cli):
    # Without any root: the files are in one folder, so there is nothing to ask.
    assert_no_root_above(cli)
    cli.write("bots/llm.py", "MODEL = None\nCACHE = {}")
    for side in ("old", "new"):
        body = f"MINE = WORDS\n{ONE_PLACE_BODY}"
        setup = ONE_PLACE.format(words=WORDS[side])
        write_bots(cli, f"bots/{side}.py", bot(side, body, name="bot"), setup=setup, side=side)
    how = ["prompt", "setting", "setdefault", "cache"]
    assert compare_all(cli, ["bots/old.py:bot", "bots/new.py:bot"], how) == ""


def test_one_file(cli: Cli):
    # The agents share its module-level settings, but no longer what they change in them.
    cli.write("llm.py", "MODEL = None\nCACHE = {}")
    bots = [bot(side, f"MINE = {WORDS[side]}\n{ONE_PLACE_BODY}") for side in ("old", "new")]
    write_bots(cli, "agents.py", *bots)
    before = dict(os.environ), list(sys.path), os.getcwd()
    assert compare_all(cli, ["agents.py:old", "agents.py:new"], ["prompt", "cache"]) == ""
    assert (dict(os.environ), list(sys.path), os.getcwd()) == before
    assert not {"llm", "agents"} & set(sys.modules)


def test_payease_from_two_checkouts(cli: Cli):
    # One of them holds AgentTrial itself and usually the .venv, which both versions use.
    copy = cli.cwd / "examples" / "payease"
    shutil.copytree(DEMO, copy, ignore=shutil.ignore_patterns("__pycache__", ".agenttrial"))
    mark_root(cli, ".")
    done = cli(
        *("run", "--old", f"{copy}/agent.py:v1", "--new", f"{DEMO}/agent.py:v2"),
        *("--suite", DEMO / "tests.yaml", "--out-dir", "runs"),
        code=1,
    )
    assert row(done.out, "refund_failed_payment").startswith("refund_failed_payment REGRESSION")
    [line] = done.err.splitlines()
    assert str(ROOT) in line or os.path.relpath(ROOT, cli.cwd) in line
