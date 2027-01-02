"""Acceptance tests for spec 008: `init`, `--version`, packaging and the documentation."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_cli_run import DEMO, ROOT, Cli, isolated, plain, row

import agenttrial

STARTERS = ("tests.yaml", "agenttrial.yaml")


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Cli]:
    yield from isolated(tmp_path, monkeypatch)


# init


def test_init_writes_files_that_work(cli: Cli):
    (cli.cwd / "tests.yaml").unlink()
    done = cli("init", code=0)
    for name in STARTERS:
        assert name in done.out + done.err
    suite = agenttrial.load_suite("tests.yaml")
    cli.run("--runs", 1, code=1)  # one run is too little data
    assert cli.calls() == 2 * len(suite.tests)


def test_starter_config_shows_the_default_of_fail_on(cli: Cli):
    cli("init", code=0)
    text = (cli.cwd / "agenttrial.yaml").read_text(encoding="utf-8")
    [line] = re.findall(r"^#? *(fail_on:.*)", text, re.MULTILINE)
    assert yaml.safe_load(line) == {"fail_on": ["REGRESSION", "INSUFFICIENT_DATA"]}


@pytest.mark.parametrize("existing", [STARTERS[:1], STARTERS[1:], STARTERS])
def test_init_never_overwrites(existing: tuple[str, ...], cli: Cli):
    (cli.cwd / "tests.yaml").unlink()
    for name in existing:
        cli.write(name, "# mine\n")
    done = cli("init", code=0)
    for name in STARTERS:
        text = (cli.cwd / name).read_text(encoding="utf-8")
        assert (text == "# mine\n") == (name in existing)
        assert text.strip()
    for name in existing:
        assert name in done.out + done.err


# The program


def test_version(cli: Cli):
    assert agenttrial.__version__ in cli("--version", code=0).out


def test_help_names_the_commands(cli: Cli):
    # Typer colors its help on GitHub Actions.
    out = plain(cli("--help", code=0).out)
    for command in ("run", "report", "init"):
        assert re.search(rf"\b{command}\b", out)


def test_package_installs_the_program():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == "agenttrial-ai"
    assert project["scripts"] == {"agenttrial": "agenttrial.cli:app"}
    names = {re.split(r"[^\w-]", needed)[0] for needed in project["dependencies"]}
    assert names == {"pydantic", "pyyaml", "typer", "rich"}


def test_installed_distribution():
    installed = metadata.distribution("agenttrial-ai")
    programs = installed.entry_points.select(group="console_scripts")
    assert {program.name: program.value for program in programs} == {
        "agenttrial": "agenttrial.cli:app"
    }


# Our own CI


def test_ci_also_runs_the_gates_with_the_lowest_versions():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    workflow: dict[str, Any] = yaml.safe_load(text)
    jobs: dict[str, dict[str, Any]] = workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "write" not in str([job.get("permissions") for job in jobs.values()])

    # The job that was there, but for the versions of its actions.
    present = jobs.pop("verify")
    assert present["strategy"]["matrix"] == {"python": ["3.11", "3.12", "3.13"]}
    used = [step["uses"].split("@")[0] for step in present["steps"] if "uses" in step]
    assert used == ["actions/checkout", "astral-sh/setup-uv"]
    commands = [step["run"] for step in present["steps"] if "run" in step]
    assert commands == ["uv sync --locked", "./scripts/verify.sh"]
    assert "UV_RESOLUTION" not in {**workflow.get("env", {}), **present.get("env", {})}

    # Every `uv run` in verify.sh syncs again, so a flag for `uv sync` alone is undone by it.
    lowest = [
        job
        for job in jobs.values()
        for step in job["steps"]
        if "./scripts/verify.sh" in step.get("run", "")
        and {**job.get("env", {}), **step.get("env", {})}.get("UV_RESOLUTION") == "lowest-direct"
    ]
    assert len(lowest) == 1, "no job runs verify.sh with UV_RESOLUTION: lowest-direct in its env"
    # These would use uv.lock as it is, or hide a failure.
    for word in ("--locked", "--frozen", "UV_LOCKED", "UV_FROZEN", "continue-on-error"):
        assert word not in str(lowest)


# The documentation


def code_blocks(name: str, language: str = r"\w*") -> list[str]:
    text = (ROOT / name).read_text(encoding="utf-8")
    return re.findall(rf"^ *```{language}\n(.*?)^ *```", text, re.DOTALL | re.MULTILINE)


def compared(text: str) -> list[tuple[str, str]]:
    """The agents after --old and --new, or `old:` and `new:` in a config file."""
    # Quotes and a comment sign may stand before a reference, but not inside.
    reference = r"[\"']?([^\s\"':]+):\w+"
    pairs = []
    for old, new in (("--old[ =]+", "--new[ =]+"), (r"^[# ]*old: *", r"^[# ]*new: *")):
        found = [re.findall(side + reference, text, re.MULTILINE) for side in (old, new)]
        pairs += zip(*found, strict=True)
    return pairs


def paragraphs(name: str) -> list[str]:
    text = (ROOT / name).read_text(encoding="utf-8")
    return [" ".join(part.split()) for part in re.split(r"\n\s*\n", text)]


def test_ci_workflow_compares_two_checkouts():
    workflows: list[dict[Any, Any]] = [
        data
        for data in map(yaml.safe_load, code_blocks("docs/ci.md", "ya?ml"))
        if isinstance(data, dict) and "jobs" in data
    ]
    two_checkouts = 0
    for workflow in workflows:
        triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads `on` as true
        assert triggers == "pull_request" or "pull_request" in list(triggers or [])
        # It would run a stranger's code with the repository's secrets.
        assert "pull_request_target" not in str(workflow)
        # Without the key, the token gets the repository's default, which may be to write.
        assert "permissions" in workflow
        jobs = list(workflow["jobs"].values())
        assert "write" not in str([part.get("permissions") for part in (workflow, *jobs)])
        steps = [step for job in jobs for step in job["steps"]]
        commands = "\n".join(step.get("run", "") for step in steps)
        assert "git+https://github.com/AnshAggr1303/agenttrial" in commands
        assert "agenttrial run" in commands
        # Forks get no secrets, so nothing could run there.
        for job in jobs:
            same = "github.event.pull_request.head.repo.full_name == github.repository"
            assert same in job["if"]

        checkouts = [
            step.get("with", {})
            for step in steps
            if step.get("uses", "").split("@")[0] == "actions/checkout"
        ]
        # The agents could read a token that stays in .git/config.
        assert [given.get("persist-credentials") for given in checkouts] == [False] * len(checkouts)
        [(old, new)] = compared(commands)
        if len(checkouts) == 1:
            continue
        two_checkouts += 1
        [base] = [given for given in checkouts if "base" in str(given.get("ref", ""))]
        [head] = [given for given in checkouts if given is not base]
        assert "base" not in str(head.get("ref", ""))
        # Old is the file in the base branch's directory, new the same one in the other.
        folders = [str(given.get("path", ".")).strip("./") for given in (base, head)]
        assert folders[0] != folders[1]
        inside = [f"{folder}/" if folder else "" for folder in folders]
        files = [file.removeprefix("./") for file in (old, new)]
        assert files[0].startswith(inside[0]) and files[1].startswith(inside[1])
        assert files[0].removeprefix(inside[0]) == files[1].removeprefix(inside[1])
    assert two_checkouts == 1


def test_ci_guide_still_shows_two_agents_of_one_project():
    [_] = [
        block
        for block in code_blocks("docs/ci.md", "python")
        if block.count("@agenttrial.agent(") == 2
    ]
    pairs = [pair for block in code_blocks("docs/ci.md") for pair in compared(block)]
    assert any(old == new for old, new in pairs), "no command compares agents of one file"


@pytest.mark.parametrize("name", ["docs/ci.md", "README.md"])
def test_docs_no_longer_refuse_two_checkouts(name: str):
    text = " ".join(paragraphs(name))
    assert not re.search(r"(n't|n\u2019t| not)( yet)? supported", text)
    assert not re.search(
        r"(must|have to|need to) be (two agents )?in one file", text, re.IGNORECASE
    )
    assert "One file only" not in text
    assert "agenttrial/issues/24" not in text


@pytest.mark.parametrize("name", ["docs/ci.md", "README.md"])
def test_docs_say_what_versions_still_share(name: str):
    parts = paragraphs(name)
    # Together, so that it can be found: in one paragraph or list.
    words = ("shared?", "installed packages", "absolute paths?", "dependenc(?:y|ies)")
    assert any(all(re.search(word, part, re.IGNORECASE) for word in words) for part in parts)
    # Where a version starts, and why a plain copy doesn't start in its own directory.
    words = ("copy", r"\.git\b", r"pyproject\.toml", "--old-dir", "--new-dir")
    assert any(all(re.search(word, part) for word in words) for part in parts)


@pytest.mark.parametrize("name", ["docs/ci.md", "README.md"])
def test_docs_say_how_versions_can_be_the_same_by_mistake(name: str):
    text = (ROOT / name).read_text(encoding="utf-8")
    lead = r"^(?:#+ |[-*] )?(?:\*\*)?Make sure the versions are really different\b"
    # Up to the next heading.
    [note] = re.findall(rf"{lead}(.*?)(?=^#|\Z)", text, re.DOTALL | re.MULTILINE)
    assert "module-level" in note
    assert "warn" in note.lower()


def test_ci_guide_says_when_max_cost_works():
    text = (ROOT / "docs" / "ci.md").read_text(encoding="utf-8")
    paragraphs = [" ".join(part.split()) for part in re.split(r"\n\s*\n", text)]
    said = [part for part in paragraphs if "--max-cost" in part and "record_usage" in part]
    assert any(re.search(r"only works|no effect|does nothing", part) for part in said), said


def test_readme_shows_real_output(cli: Cli):
    done = cli("run", "--config", DEMO / "agenttrial.yaml", "--out-dir", "runs", code=1)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    for test in agenttrial.load_suite(DEMO / "tests.yaml").tests:
        assert row(done.out, test.id) in lines
    assert "agenttrial run" in text


def test_docs_install_our_package():
    # `agenttrial` on PyPI is someone else's package. Ours is `agenttrial-ai`, there or on GitHub.
    readme = ROOT / "README.md"
    docs = [file for file in (ROOT / "docs").rglob("*.md") if "specs" not in file.parts]
    command = re.compile(
        r"(?:pip3? install|pipx (?:install|run)|uv add|uvx|uv tool (?:install|run))\b[^`\n;&|]*"
    )
    name = re.compile(r"(?<![\w/.-])agenttrial.*")
    source = re.compile(
        r"agenttrial-ai(?:\[[^\]]*\])?"
        r"(?: @ git\+https://github\.com/AnshAggr1303/agenttrial(?![\w-])|(?![\w.\[-]|\s*@))"
    )
    # The docs may hold no wrong name today, so show that the pattern would reject one.
    for good in ("", "[anthropic]", "==0.1", "[anthropic]>=0.1"):
        assert source.match(f"agenttrial-ai{good}")
    for bad in ("", "[x]", "==1", "-ai2", "-ai @ git+https://github.com/other/agenttrial"):
        assert not source.match(f"agenttrial{bad}")
    ours = set()
    for file in (readme, DEMO / "README.md", *docs):
        for line in command.findall(file.read_text(encoding="utf-8")):
            if found := name.search(line):
                assert source.match(found[0]), f"{file.name}: {line}"
                ours.add(file.name)
    assert {"README.md", "ci.md"} <= ours
    text = readme.read_text(encoding="utf-8")
    assert re.search(r"^pip install agenttrial-ai$", text, re.MULTILINE)
    assert "on PyPI yet" not in " ".join(text.split())


@pytest.mark.parametrize("name", ["docs/ci.md", "README.md"])
def test_docs_name_the_labels_that_fail_by_default(name: str):
    text = (ROOT / name).read_text(encoding="utf-8")
    paragraphs = [" ".join(part.split()) for part in re.split(r"\n\s*\n", text)]
    words = ("default", "--fail-on", "`REGRESSION`", "`INSUFFICIENT_DATA`")
    assert any(all(word in part for word in words) for part in paragraphs)
    assert "`REGRESSION` alone" not in text
    assert "By default that exits 0" not in " ".join(text.split())
