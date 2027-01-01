"""Acceptance tests for ADR-0003: where each version starts, and files that both would share."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from process_helpers import assert_no_root_above, bot, events, mark_root, suite, write_bots
from test_cli_run import Cli, Result, isolated, squash

FEW = ("--runs", 1, "--fail-on", "REGRESSION")  # one run is too little data, which fails


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.delenv("PYTHONPATH")
    for made in isolated(tmp_path, monkeypatch):
        assert_no_root_above(made)
        made.write("tests.yaml", suite(1, hard="a question"))
        yield made


def write_pair(cli: Cli, old: str, new: str, setup: str = "", body: str = "return {!r}") -> None:
    """An agent called `bot` in each of these files, with different replies."""
    for side, file, reply in (("old", old, "good"), ("new", new, "bad")):
        write_bots(cli, file, bot(side, body.format(reply), name="bot"), setup=setup, side=side)


def started_in(cli: Cli) -> tuple[Path, Path]:
    """The current directory of each version, which must be the same for loading and running."""
    noted = events(cli)
    found = []
    for side in ("old", "new"):
        places = {*noted.of("load", side).values("cwd"), *noted.of("start", side).values("cwd")}
        assert len(noted.of("start", side)) == 1
        [place] = places
        found.append(Path(place))
    return found[0], found[1]


def check_directories(cli: Cli, done: Result, here: Path, old: Path, new: Path) -> None:
    """They started there, the report says so, and stderr does if they differ."""
    assert started_in(cli) == (old, new)
    settings = json.loads(done.out)["settings"]
    assert (here / settings["old_dir"]).resolve() == old
    assert (here / settings["new_dir"]).resolve() == new
    if old == new:
        assert done.err == ""
        return
    [line] = done.err.splitlines()
    # Written out in full or from the command's directory, as the message likes.
    named = {(here / word.strip("'\"`,;:()")).resolve() for word in line.split()}
    assert {old, new} <= named, line


# Where the versions start


@pytest.mark.parametrize(
    ("old", "marker"),
    [("bots/v1.py", ".git/"), ("bots/v1.py", ".git"), ("base/v1.py", "pyproject.toml")],
    ids=["repository", "worktree", "copy without a marker"],
)
def test_one_root_means_the_commands_directory(
    old: str, marker: str, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    # A copy without .git or pyproject.toml belongs to the project around it.
    mark_root(cli, "project", marker)
    write_pair(cli, f"project/{old}", "project/other/v2.py")
    here = cli.cwd / "project" / "sub"
    here.mkdir()
    monkeypatch.chdir(here)
    done = cli(
        *("run", "--old", f"../{old}:bot", "--new", "../other/v2.py:bot"),
        *("--suite", "../../tests.yaml", "--json", "-", *FEW),
        code=0,
    )
    check_directories(cli, done, here, here, here)


@pytest.mark.parametrize(
    ("roots", "files", "quiet"),
    [
        pytest.param(
            {"old": ".git/", "new": "pyproject.toml"},
            ("old/bots/agent.py", "new/bots/agent.py"),
            False,
            id="side by side",
        ),
        pytest.param(
            {"base": ".git", ".": ".git/"},
            ("base/agent.py", "bots/agent.py"),
            True,
            id="old inside new, quiet",
        ),
        pytest.param(
            {".": ".git/", "services/a": "pyproject.toml", "services/b": "pyproject.toml"},
            ("services/a/src/agent.py", "services/b/src/agent.py"),
            False,
            id="the nearest root counts",
        ),
    ],
)
def test_two_roots_start_in_their_own(
    roots: dict[str, str], files: tuple[str, str], quiet: bool, cli: Cli
):
    for folder, marker in roots.items():
        mark_root(cli, folder, marker)
    write_pair(cli, *files)
    old, new = (
        max(
            (cli.cwd / root for root in roots if (cli.cwd / file).is_relative_to(cli.cwd / root)),
            key=lambda root: len(root.parts),
        )
        for file in files
    )
    args = ("--quiet",) if quiet else ()
    done = cli("run", "--old", f"{files[0]}:bot", "--new", f"{files[1]}:bot", "--json", "-", *FEW)
    check_directories(cli, done, cli.cwd, old, new)
    if quiet:
        shown = cli("run", "--old", f"{files[0]}:bot", "--new", f"{files[1]}:bot", *args, *FEW)
        assert shown.err == done.err


@pytest.mark.parametrize("rooted", [(), ("old",), ("new",)], ids=["neither", "old", "new"])
def test_without_a_root_we_ask(rooted: tuple[str, ...], cli: Cli):
    for folder in rooted:
        mark_root(cli, folder)
    write_pair(cli, "old/agent.py", "new/agent.py")
    references = ("--old", "old/agent.py:bot", "--new", "new/agent.py:bot")
    cli.refused("run", *references, says=("--old-dir", "--new-dir"))
    assert events(cli) == []  # nothing was loaded


@pytest.mark.parametrize(
    ("roots", "config", "flags", "expected"),
    [
        pytest.param((), "", ("a", "b"), ("a", "b"), id="no root"),
        pytest.param((".",), "", ("a", "b"), ("a", "b"), id="one root"),
        pytest.param(("old", "new"), "", ("a", "a"), ("a", "a"), id="two roots, one directory"),
        pytest.param(("old", "new"), "", ("a", None), ("a", "new"), id="only old"),
        pytest.param((".",), "", (None, "b"), (".", "b"), id="only new"),
        # Paths in the config start at the config's directory, those of a flag here.
        pytest.param(("old", "new"), "old_dir: a\nnew_dir: .", (), ("conf/a", "conf"), id="config"),
        pytest.param(
            ("old", "new"),
            "old_dir: a\nnew_dir: nowhere",
            (None, "b"),
            ("conf/a", "b"),
            id="a flag wins over the config",
        ),
    ],
)
def test_given_directories_win(
    roots: tuple[str, ...],
    config: str,
    flags: tuple[str | None, ...],
    expected: tuple[str, str],
    cli: Cli,
):
    for root in roots:
        mark_root(cli, root)
    for folder in ("a", "b", "conf/a"):
        (cli.cwd / folder).mkdir(parents=True)
    write_pair(cli, "old/agent.py", "new/agent.py")
    cli.write("conf/agenttrial.yaml", config)
    args = [
        word
        for name, value in zip(("--old-dir", "--new-dir"), flags, strict=False)
        if value
        for word in (name, value)
    ]
    done = cli(
        *("run", "--config", "conf/agenttrial.yaml", "--suite", "tests.yaml", "--out-dir", "runs"),
        *("--old", "old/agent.py:bot", "--new", "new/agent.py:bot", "--json", "-", *args, *FEW),
        code=0,
    )
    old, new = ((cli.cwd / folder).resolve() for folder in expected)
    check_directories(cli, done, cli.cwd, old, new)


@pytest.mark.parametrize("side", ["old", "new"])
@pytest.mark.parametrize("folder", ["nowhere", "tests.yaml"], ids=["missing", "a file"])
def test_given_directory_must_be_one(folder: str, side: str, cli: Cli):
    references = ("--old", "agents.py:old", "--new", "agents.py:new")
    cli.refused("run", *references, f"--{side}-dir", folder, says=(folder,))


# Files that both versions would share. The words that they answer with come from
# atx_shared.py, which both checkouts have.


def write_checkouts(cli: Cli, old: str, new: str, setup: str, late: bool = False) -> None:
    for side, root in (("old", old), ("new", new)):
        mark_root(cli, root)
        cli.write(f"{root}/atx_shared.py", f"ANSWER = {side!r}")
        body = f"{setup}\nreturn ANSWER" if late else "return ANSWER"
        agent = bot(side, body, name="bot")
        write_bots(cli, f"{root}/bots/agent.py", agent, setup="" if late else setup, side=side)


def run_checkouts(cli: Cli, old: str, new: str) -> Result:
    references = ("--old", f"{old}/bots/agent.py:bot", "--new", f"{new}/bots/agent.py:bot")
    return cli("run", *references, "--json", "report.json", *FEW)


def assert_refused(cli: Cli, done: Result, *names: str, runs: int = 0) -> None:
    """Exit 2 naming the file, without a verdict: not printed and not saved."""
    assert done.code == 2, done
    assert done.out.strip() == ""
    for name in names:
        assert squash(name) in squash(done.err)
    assert len(events(cli).of("start")) == runs
    assert not list(cli.cwd.rglob("report.json"))


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [("old", "new", "old"), ("old", "new", "new"), ("base", ".", "base"), ("base", ".", ".")],
    ids=["old", "new", "old inside new", "new around old"],
)
def test_pythonpath_that_names_one_checkout_is_refused(
    old: str, new: str, named: str, cli: Cli, monkeypatch: pytest.MonkeyPatch
):
    write_checkouts(cli, old, new, "from atx_shared import ANSWER")
    monkeypatch.setenv("PYTHONPATH", str((cli.cwd / named).resolve()))
    assert_refused(cli, run_checkouts(cli, old, new), "atx_shared")


# How a version gets a file that isn't its own. Each line is for the agent file of one side.
def other(side: str) -> str:
    return f"sys.path.insert(0, {'../' + side!r}); from atx_only import ANSWER"


@pytest.mark.parametrize("late", [False, True], ids=["loading", "during the runs"])
@pytest.mark.parametrize("what", ["old uses new", "new uses old", "third copy"])
def test_shared_files_are_refused(what: str, late: bool, cli: Cli, monkeypatch: pytest.MonkeyPatch):
    write_checkouts(cli, "old", "new", "")
    ours = "sys.path.insert(0, str(HERE.parent)); from atx_shared import ANSWER"
    if what == "third copy":
        cli.write("third/atx_only.py", "ANSWER = 'good'")
        lines = {side: "from atx_only import ANSWER" for side in ("old", "new")}
        monkeypatch.setenv("PYTHONPATH", str(cli.cwd / "third"))
    else:
        user, _, owner = what.split()
        cli.write(f"{owner}/atx_only.py", "ANSWER = 'good'")
        lines = {owner: ours, user: other(owner)}
    for side, line in lines.items():
        body = f"{line}\nreturn ANSWER" if late else "return ANSWER"
        agent = bot(side, body, name="bot")
        file, setup = f"{side}/bots/agent.py", "" if late else line
        write_bots(cli, file, agent, setup=setup, side=side)
    assert_refused(cli, run_checkouts(cli, "old", "new"), "atx_only", runs=2 if late else 0)


@pytest.mark.parametrize(
    ("root", "copy", "name"),
    [("old", "", "pluggy"), ("new", "src/", "iniconfig")],
    ids=["root", "src"],
)
def test_installed_module_that_a_checkout_also_has_is_refused(
    root: str, copy: str, name: str, cli: Cli
):
    # Say the project itself was installed: the change in the checkout would not be used.
    write_checkouts(cli, "old", "new", f"import {name}; ANSWER = 'good'")
    cli.write(f"{root}/{copy}{name}/__init__.py", "")
    assert_refused(cli, run_checkouts(cli, "old", "new"), name)


# The documentation of the settings


def test_json_report_documents_the_directories():
    text = (Path(__file__).parents[2] / "docs" / "json-report.md").read_text(encoding="utf-8")
    for name in ("old_dir", "new_dir"):
        assert re.search(rf'^ *"{name}": ', text, re.MULTILINE), "not in the example"
        assert f"`{name}`" in text, "not explained"
