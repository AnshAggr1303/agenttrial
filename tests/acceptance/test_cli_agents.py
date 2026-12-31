"""Acceptance tests for spec 008, rule 1: finding the old and the new agent."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from test_cli_run import (
    DEMO,
    NEW,
    OLD,
    ROOT,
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


# Two checkouts whose agents change sys.path themselves. One version answers "good" and the
# other "BROKEN", and the answer comes from a module that both checkouts have, so a mix-up
# always changes the verdict.

ONE_TEST = """\
suite: small
tests:
  - {id: hard, input: a question, expect: {reply_contains: [good]}}
"""

PROJECT_AGENT = """\
import os
import sys
from pathlib import Path

import agenttrial

HERE = Path(__file__).resolve().parent
PROJECT = str(HERE.parent)
SETUP

@agenttrial.agent(version=VERSION)
async def bot(messages):
    with (HERE / "calls.log").open("a") as log:
        log.write("called\\n")
    INSIDE
    return ANSWER
"""
FRONT = "sys.path.insert(0, PROJECT)"
APPEND = "sys.path.append(os.path.join(os.path.dirname(__file__), '..'))"
IMPORT = "from atx_shared.prompt import ANSWER"
MAIN = "from agenttrial.cli import app; app(prog_name='agenttrial')"

change_path = pytest.mark.parametrize("change", [FRONT, APPEND], ids=["front", "append"])
both_ways = pytest.mark.parametrize(
    ("old", "new"), [("good", "BROKEN"), ("BROKEN", "good")], ids=["worse", "better"]
)
layouts = pytest.mark.parametrize(
    ("old_dir", "new_dir"),
    [("old", "new"), ("base", "."), (".", "base")],
    ids=["side by side", "old inside new", "new inside old"],
)


def write_agent(
    cli: Cli, file: str, version: str, *setup: str, inside: str = "pass", answer: str = "ANSWER"
) -> str:
    source = PROJECT_AGENT.replace("SETUP", "\n".join(setup)).replace("INSIDE", inside)
    source = source.replace("VERSION", repr(version)).replace("return ANSWER", f"return {answer}")
    cli.write(file, source)
    return f"{file}:bot"


def write_shared(cli: Cli, root: str, answer: str) -> None:
    cli.write(f"{root}/atx_shared/__init__.py", "")
    cli.write(f"{root}/atx_shared/prompt.py", f"ANSWER = {answer!r}")


def write_project(
    cli: Cli, root: str, version: str, answer: str, *setup: str, inside: str = "pass"
) -> str:
    """A checkout with bots/agent.py and atx_shared/prompt.py. Returns the reference."""
    write_shared(cli, root, answer)
    return write_agent(cli, f"{root}/bots/agent.py", version, *setup, inside=inside)


def compare(cli: Cli, old: str, new: str, *args: object, runs: int = 6) -> Result:
    suite = cli.write("tests.yaml", ONE_TEST)
    out_dir = cli.cwd / "runs"
    where = ("--suite", suite, "--out-dir", out_dir, "--runs", runs)
    return cli("run", "--old", old, "--new", new, *where, *args)


def assert_right_verdict(
    done: Result, old: str = "good", new: str = "BROKEN", runs: int = 6
) -> None:
    start, code = {
        ("good", "BROKEN"): (f"hard REGRESSION {runs}/{runs} 0/{runs} ", 1),
        ("BROKEN", "good"): (f"hard IMPROVEMENT 0/{runs} {runs}/{runs} ", 0),
    }[old, new]
    assert done.code == code, done
    assert row(done.out, "hard").startswith(start)
    assert done.err == ""


def assert_refused(done: Result, cli: Cli) -> None:
    assert done.code == 2, done
    assert done.out.strip() == ""
    assert "atx_shared" in squash(done.err)
    assert cli.calls() == 0


def assert_never_mixed_up(done: Result, cli: Cli) -> None:
    """For a sys.path on which the other checkout comes first: refusing is fine too."""
    if done.code == 2:
        assert_refused(done, cli)
    else:
        assert_right_verdict(done)


def test_total_regression_is_found_when_both_add_their_project_to_the_path(cli: Cli):
    old = write_project(cli, "old", "one", "good", FRONT, IMPORT)
    new = write_project(cli, "new", "two", "BROKEN", FRONT, IMPORT)
    assert_right_verdict(compare(cli, old, new, runs=20), runs=20)


@change_path
@layouts
@both_ways
def test_parent_directory_in_the_path(
    old: str, new: str, old_dir: str, new_dir: str, change: str, cli: Cli
):
    references = (
        write_project(cli, old_dir, "one", old, change, IMPORT),
        write_project(cli, new_dir, "two", new, change, IMPORT),
    )
    assert_right_verdict(compare(cli, *references), old, new)


@both_ways
def test_module_references_with_the_same_base(old: str, new: str, cli: Cli):
    write_project(cli, "old", "one", old, FRONT, IMPORT)
    write_project(cli, "new", "two", new, FRONT, IMPORT)
    assert_right_verdict(compare(cli, "old.bots.agent:bot", "new.bots.agent:bot"), old, new)


@both_ways
def test_agent_file_was_renamed(old: str, new: str, cli: Cli):
    for root, file, answer in (("old", "agent.py", old), ("new", "bot.py", new)):
        write_shared(cli, root, answer)
        write_agent(cli, f"{root}/bots/{file}", root, FRONT, IMPORT)
    assert_right_verdict(compare(cli, "old/bots/agent.py:bot", "new/bots/bot.py:bot"), old, new)


@pytest.mark.parametrize(
    ("files", "imports", "answer"),
    [
        ({"atx_shared.py": "ANSWER = {!r}"}, "from atx_shared import ANSWER", "ANSWER"),
        (
            {
                "atx_shared/__init__.py": "from .deep import ANSWER",
                "atx_shared/deep/__init__.py": "from atx_shared.deep.prompt import ANSWER",
                "atx_shared/deep/prompt.py": "ANSWER = {!r}",
            },
            "import atx_shared",
            "atx_shared.ANSWER",
        ),
        (
            {
                "atx_shared/__init__.py": "",
                "atx_shared/deep/__init__.py": "",
                "atx_shared/deep/prompt.py": "ANSWER = {!r}",
            },
            "import atx_shared.deep.prompt",
            "atx_shared.deep.prompt.ANSWER",  # looked up during the run
        ),
        (
            {"atx_shared/prompt.py": "ANSWER = {!r}"},
            "from atx_shared import prompt",
            "prompt.ANSWER",
        ),
        (
            {"atx_shared/deep/prompt.py": "ANSWER = {!r}"},
            "import atx_shared.deep.prompt",
            "atx_shared.deep.prompt.ANSWER",
        ),
    ],
    ids=["module", "re-exported", "submodule", "no __init__", "no __init__, nested"],
)
def test_kinds_of_packages(files: dict[str, str], imports: str, answer: str, cli: Cli):
    # One checkout inside the other is the harder case.
    references = []
    for root, version, text in (("base", "one", "good"), (".", "two", "BROKEN")):
        for name, source in files.items():
            cli.write(f"{root}/{name}", source.format(text))
        file = f"{root}/bots/agent.py"
        references.append(write_agent(cli, file, version, FRONT, imports, answer=answer))
    assert_right_verdict(compare(cli, references[0], references[1]))


@pytest.mark.parametrize(
    "before", ["", "import atx_shared", IMPORT], ids=["nothing", "its package", "the same"]
)
@pytest.mark.parametrize(
    ("old_dir", "new_dir"), [("old", "new"), ("base", ".")], ids=["side by side", "old inside new"]
)
def test_late_import_after_a_path_change_is_never_mixed_up(
    old_dir: str, new_dir: str, before: str, cli: Cli
):
    # `before` is what was imported already when the agent was loaded.
    references = [
        write_project(cli, root, version, f"from-{version}", APPEND, before, inside=IMPORT)
        for root, version in ((old_dir, "one"), (new_dir, "two"))
    ]
    done = compare(cli, references[0], references[1])
    for version, found in zip(("one", "two"), replies(cli, done.out), strict=True):
        [reply] = found
        assert reply == f"from-{version}" or reply.startswith(
            ("ModuleNotFoundError", "ImportError")
        )


# The other checkout is in sys.path


def run_with_pythonpath(cli: Cli, folder: str, *setup: str) -> Result:
    """The installed command, in a process with one of the checkouts in PYTHONPATH."""
    write_project(cli, "old", "one", "good", *setup, IMPORT)
    write_project(cli, "new", "two", "BROKEN", *setup, IMPORT)
    cli.write("tests.yaml", ONE_TEST)
    env = {**os.environ, "PYTHONPATH": str(cli.cwd / folder), "PYTHONDONTWRITEBYTECODE": "1"}
    args = ("run", "--old", "old/bots/agent.py:bot", "--new", "new/bots/agent.py:bot")
    done = subprocess.run(
        [sys.executable, "-P", "-c", MAIN, *args, "--runs", "6"],
        cwd=cli.cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "Traceback" not in done.stdout + done.stderr
    return Result(done.returncode, done.stdout, done.stderr)


@pytest.mark.parametrize("folder", ["old", "new"])
def test_pythonpath_names_one_checkout(folder: str, cli: Cli):
    # Neither agent says where atx_shared is, so there is only the one in PYTHONPATH.
    assert_refused(run_with_pythonpath(cli, folder), cli)


@pytest.mark.parametrize("folder", ["old", "new"])
def test_pythonpath_and_an_agent_that_changes_the_path(folder: str, cli: Cli):
    assert_right_verdict(run_with_pythonpath(cli, folder, FRONT))


def test_pythonpath_comes_before_what_the_agent_appends(cli: Cli):
    assert_never_mixed_up(run_with_pythonpath(cli, "old", APPEND), cli)


@pytest.mark.parametrize("here", ["old", "new"])
def test_current_directory_is_one_checkout(here: str, cli: Cli, monkeypatch: pytest.MonkeyPatch):
    # As with `python -m`, which puts "" into sys.path.
    write_project(cli, "old", "one", "good", APPEND, IMPORT)
    write_project(cli, "new", "two", "BROKEN", APPEND, IMPORT)
    monkeypatch.syspath_prepend("")
    monkeypatch.chdir(cli.cwd / here)
    done = compare(cli, "../old/bots/agent.py:bot", "../new/bots/agent.py:bot")
    assert_never_mixed_up(done, cli)


@pytest.mark.parametrize(
    ("old_dir", "new_dir", "used"),
    [
        ("old", "new", "old"),
        ("old", "new", "new"),
        ("base", ".", "base"),
        ("base", ".", "."),
        (".", "base", "base"),
        (".", "base", "."),
    ],
)
def test_same_file_from_inside_one_checkout_is_refused(
    old_dir: str, new_dir: str, used: str, cli: Cli
):
    # Both agents name the same checkout, so nothing but refusing is right.
    change = f"sys.path.insert(0, {str((cli.cwd / used).resolve())!r})"
    old = write_project(cli, old_dir, "one", "good", change, IMPORT)
    new = write_project(cli, new_dir, "two", "BROKEN", change, IMPORT)
    assert_refused(compare(cli, old, new), cli)


def test_same_file_under_another_module_name_is_refused(cli: Cli):
    old = write_project(cli, "old", "one", "good", FRONT, IMPORT)
    top = f"sys.path.insert(0, {str(cli.cwd)!r})"
    new = write_project(
        cli, "new", "two", "BROKEN", top, "from old.atx_shared.prompt import ANSWER"
    )
    assert_refused(compare(cli, old, new), cli)


# Sharing that is meant


def test_two_agents_in_one_file_share_a_module(cli: Cli):
    write_shared(cli, ".", "good")
    write_agent(cli, "bots/agent.py", "one", FRONT, IMPORT)
    with (cli.cwd / "bots/agent.py").open("a") as file:
        file.write(
            "\n@agenttrial.agent(version='two')\nasync def bot2(messages):\n"
            "    return 'BROKEN' if ANSWER == 'good' else 'good'\n"
        )
    assert_right_verdict(compare(cli, "bots/agent.py:bot", "bots/agent.py:bot2"))


COMMON_ANSWERS = ("f'good {WORD}'", "f'BROKEN {WORD}'")


def assert_both_used_it(done: Result, cli: Cli) -> None:
    assert_right_verdict(done)
    assert replies(cli, done.out) == ({"good common"}, {"BROKEN common"})


def test_two_files_in_one_directory_share_a_sibling(cli: Cli):
    cli.write("bots/atx_common.py", "WORD = 'common'")
    old, new = (
        write_agent(cli, f"bots/{name}.py", name, "from atx_common import WORD", answer=answer)
        for name, answer in zip(("first", "second"), COMMON_ANSWERS, strict=True)
    )
    assert_both_used_it(compare(cli, old, new), cli)


@pytest.mark.parametrize(
    ("setup", "inside"),
    [
        (("sys.path.insert(0, COMMON)", "from atx_words import WORD"), "pass"),
        (("sys.path.append(ROOT)", "from atx_common.atx_words import WORD"), "pass"),
        ((), "sys.path.insert(0, COMMON); from atx_words import WORD"),
    ],
    ids=["its directory", "the project root", "during the run"],
)
def test_two_directories_share_a_module_outside_both(setup: tuple[str, ...], inside: str, cli: Cli):
    cli.write("atx_common/atx_words.py", "WORD = 'common'")
    paths = ("ROOT = str(HERE.parents[1])", "COMMON = os.path.join(ROOT, 'atx_common')")
    old, new = (
        write_agent(cli, f"bots/{name}/agent.py", name, *paths, *setup, inside=inside, answer=text)
        for name, text in zip(("v1", "v2"), COMMON_ANSWERS, strict=True)
    )
    assert_both_used_it(compare(cli, old, new), cli)


@pytest.mark.parametrize(("old_dir", "new_dir"), [("base", "."), (".", "base")])
def test_packages_installed_inside_one_checkout_are_shared(
    old_dir: str, new_dir: str, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    # The usual .venv in the project root, with the other version checked out into base/.
    installed = cli.write(".venv/lib/python3/site-packages/atx_lib.py", "WORD = 'common'").parent
    cli.write(".venv/lib/python3/site-packages/atx_late.py", "")
    monkeypatch.syspath_prepend(str(installed))
    old, new = (
        write_agent(
            cli,
            f"{root}/bots/agent.py",
            root,
            "from atx_lib import WORD",
            inside="import atx_late",
            answer=answer,
        )
        for root, answer in zip((old_dir, new_dir), COMMON_ANSWERS, strict=True)
    )
    assert_both_used_it(compare(cli, old, new), cli)


def test_payease_from_two_checkouts(cli: Cli):
    # agenttrial itself is inside one of them, and both agents use it.
    copy = cli.cwd / "examples" / "payease"
    shutil.copytree(DEMO, copy, ignore=shutil.ignore_patterns("__pycache__", ".agenttrial"))
    done = cli(
        *("run", "--old", f"{copy}/agent.py:v1", "--new", f"{DEMO}/agent.py:v2"),
        *("--suite", DEMO / "tests.yaml", "--out-dir", "runs"),
        code=1,
    )
    assert row(done.out, "refund_failed_payment").startswith("refund_failed_payment REGRESSION")
    assert done.err == ""
    assert ROOT in DEMO.parents


# Imports during the runs


@pytest.mark.parametrize("late", [("one", "two"), ("one",), ("two",)], ids=["both", "old", "new"])
def test_module_first_imported_during_the_runs_is_warned_about(late: tuple[str, ...], cli: Cli):
    # The agent changes sys.path when it is called: too late to keep the versions apart.
    references = []
    for root, version, answer in (("old", "one", "good"), ("new", "two", "BROKEN")):
        if version in late:
            inside = f"{FRONT}; {IMPORT}"
            references.append(write_project(cli, root, version, answer, inside=inside))
        else:
            references.append(write_project(cli, root, version, answer, FRONT, IMPORT))
    done = compare(cli, references[0], references[1], "--json", "-")
    assert "atx_shared" in squash(done.err)
    assert json.loads(done.out)["tests"]  # the warning is not in the way of the report


def test_other_late_imports_are_not_warned_about(cli: Cli):
    late = "import colorsys"  # standard library, and rarely loaded
    old = write_project(cli, "old", "one", "good", FRONT, IMPORT, inside=late)
    new = write_project(cli, "new", "two", "BROKEN", FRONT, IMPORT, inside=late)
    assert_right_verdict(compare(cli, old, new))


# The calling process


@pytest.mark.parametrize("loaded", [None, "old", "new", "elsewhere"])
def test_calling_process_is_left_as_it_was(
    loaded: str | None, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    old = write_project(cli, "old", "one", "good", FRONT, IMPORT)
    new = write_project(cli, "new", "two", "BROKEN", FRONT, IMPORT)
    write_shared(cli, "elsewhere", "neither")
    if loaded:
        with monkeypatch.context() as patch:
            patch.syspath_prepend(str(cli.cwd / loaded))
            importlib.import_module("atx_shared.prompt")
    modules: dict[str, ModuleType] = dict(sys.modules)
    path, ours = list(sys.path), modules_below(cli.cwd)
    assert len(ours) == (2 if loaded else 0)

    done = compare(cli, old, new)
    if loaded != "elsewhere":  # the contract doesn't say who wins there
        assert_never_mixed_up(done, cli)
    assert sys.path == path
    assert modules_below(cli.cwd) == ours
    assert [name for name, module in modules.items() if sys.modules.get(name) is not module] == []
    if loaded:
        assert sys.modules["atx_shared"].prompt is modules["atx_shared.prompt"]
