"""Acceptance tests for the release: its version, its changelog and release.yml.

The slow tests run the `run:` steps of the `build` job in a temporary copy of this repo, as
GitHub would, because a version check that is only read and never run can be wrong unnoticed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml
from packaging.version import Version

import agenttrial

ROOT = Path(__file__).parents[2]
VERSION = agenttrial.__version__
TAG = f"v{VERSION}"
BIN = Path(sys.prefix) / "bin"
SHELLS = {
    None: ["bash", "-e"],
    "bash": ["bash", "--noprofile", "--norc", "-eo", "pipefail"],
    "python": ["python"],
}


def workflow() -> dict[Any, Any]:
    path = ROOT / ".github" / "workflows" / "release.yml"
    assert path.is_file(), "there is no .github/workflows/release.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def using(job: dict[str, Any], action: str) -> list[dict[str, Any]]:
    """The inputs (`with`) of each step of the job that uses the action."""
    steps = [step for step in job["steps"] if step.get("uses", "").startswith(f"{action}@")]
    return [step.get("with") or {} for step in steps]


def test_version_sources_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [each["version"] for each in lock["package"] if each["name"] == project["name"]]
    assert [project["version"], *locked] == [VERSION, VERSION]
    # A lower bound, so that the next version does not break this test.
    assert Version(VERSION) >= Version("0.1.0a1")


def test_changelog_describes_this_version():
    path = ROOT / "CHANGELOG.md"
    assert path.is_file(), "there is no CHANGELOG.md"
    sections = re.split(r"^#{1,2} +", path.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]
    entries = {
        title: body.strip() for title, _, body in (each.partition("\n") for each in sections)
    }
    exact = re.compile(rf"(?<![\d.]){re.escape(VERSION)}(?![\w.])")
    assert [body for title, body in entries.items() if exact.search(title) and body], entries


def test_only_a_published_release_starts_it():
    flow = workflow()
    # YAML 1.1 reads the key `on` as True.
    assert flow.get("on", flow.get(True)) in (
        {"release": {"types": ["published"]}},
        {"release": {"types": "published"}},
    )


def test_only_publish_may_write_and_only_an_id_token():
    flow = workflow()
    for name, job in flow["jobs"].items():
        allowed = job.get("permissions", flow.get("permissions"))
        # Without the key, the repository's settings decide, and they may allow writing.
        assert isinstance(allowed, dict), f"{name} must list its permissions, not {allowed!r}"
        writes = [scope for scope, access in allowed.items() if access == "write"]
        assert writes == (["id-token"] if name == "publish" else []), name
    assert "id-token" not in (flow.get("permissions") or {})


def test_publish_waits_for_a_build_that_passed():
    jobs = workflow()["jobs"]
    needs = jobs["publish"]["needs"]
    assert "build" in ([needs] if isinstance(needs, str) else needs)
    # These would let `publish` run after a failed check.
    assert not re.search(r"always|failure|cancelled", str(jobs["publish"].get("if", "")))
    for part in (jobs["build"], *jobs["build"]["steps"]):
        assert not part.get("continue-on-error"), part
    environment = jobs["publish"]["environment"]
    assert (environment["name"] if isinstance(environment, dict) else environment) == "pypi"


def test_publish_uploads_the_tested_artifact_and_nothing_else():
    jobs = workflow()["jobs"]
    [uploaded] = using(jobs["build"], "actions/upload-artifact")
    [downloaded] = using(jobs["publish"], "actions/download-artifact")
    [published] = using(jobs["publish"], "pypa/gh-action-pypi-publish")
    # No checkout, and no `run:` step that could rebuild or change the files.
    assert len(jobs["publish"]["steps"]) == 2
    assert downloaded["name"] == uploaded.get("name", "artifact")
    folder = Path(published.get("packages-dir", "dist"))
    assert Path(downloaded.get("path", ".")) == folder
    assert "repository-url" not in published, "the default is PyPI"


def test_build_checks_out_the_release():
    [checkout] = using(workflow()["jobs"]["build"], "actions/checkout")
    # Without `ref` it is the released tag.
    assert re.search(r"tag_name|github\.(ref|sha)", checkout.get("ref", "github.ref"))


def test_no_secrets():
    # Dumped again, so that a comment may still say "no API tokens".
    text = yaml.safe_dump(workflow())
    found = re.search(
        r"secrets\b|password|api[_-]?token|github\.token|TWINE_|UV_PUBLISH", text, re.I
    )
    assert not found, found


def test_no_expression_inside_a_script():
    # GitHub pastes `${{ }}` into the script, so a tag name could run as code. Use `env:`.
    for job in workflow()["jobs"].values():
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step


class Built(NamedTuple):
    passed: bool
    log: str
    artifact: list[str]


def resolve(value: object, known: dict[str, str]) -> str:
    def look_up(match: re.Match[str]) -> str:
        assert match[1] in known, f"this harness can't resolve {match[0]}, only {sorted(known)}"
        return known[match[1]]

    return re.sub(r"\$\{\{\s*(.+?)\s*\}\}", look_up, str(value))


def steps_pass(repo: Path, temp: Path, tag: str, log: list[str]) -> bool:
    """Runs the `run:` steps of the build job in order, until one fails."""
    flow = workflow()
    job = flow["jobs"]["build"]
    files = {name: temp / name for name in ("GITHUB_ENV", "GITHUB_PATH", "GITHUB_OUTPUT")}
    for file in (*files.values(), temp / "GITHUB_STEP_SUMMARY"):
        file.touch()

    # A plain Python with pip, like a runner has. The project's .venv must not be reachable, and
    # a new HOME keeps what a step installs for the user off this machine.
    python = ["uv", "venv", "--quiet", "--seed", "--python", sys.executable, temp / "python"]
    subprocess.run(python, check=True)
    cache = subprocess.run(["uv", "cache", "dir"], check=True, capture_output=True, text=True)
    hidden = re.compile(r"(UV|PIP|PYTHON|PYTEST|VIRTUAL_ENV|GITHUB|RUNNER)")
    path = [each for each in os.environ["PATH"].split(os.pathsep) if Path(each) != BIN]
    env = {key: value for key, value in os.environ.items() if not hidden.match(key)} | {
        "PATH": os.pathsep.join([str(temp / "python" / "bin"), *path]),
        "HOME": str(temp),
        "UV_CACHE_DIR": cache.stdout.strip(),
        "CI": "true",
        "RUNNER_TEMP": str(temp),
        "GITHUB_WORKSPACE": str(repo),
        "GITHUB_REF": f"refs/tags/{tag}",
        "GITHUB_REF_NAME": tag,
        "GITHUB_STEP_SUMMARY": str(temp / "GITHUB_STEP_SUMMARY"),
        **{name: str(file) for name, file in files.items()},
    }
    known = expressions(repo, temp, tag)
    for part in (flow, job):
        env |= {key: resolve(value, known) for key, value in (part.get("env") or {}).items()}

    defaults: dict[str, Any] = {}
    for part in (flow, job):
        defaults |= (part.get("defaults") or {}).get("run") or {}
    for step in job["steps"]:
        assert "if" not in step, f"this harness can't decide {step['if']!r}"
        if "run" not in step:
            continue
        step = defaults | step
        script = temp / "script"
        script.write_text(step["run"], encoding="utf-8")
        own = {key: resolve(value, known) for key, value in (step.get("env") or {}).items()}
        done = subprocess.run(
            [*SHELLS[step.get("shell")], script],
            cwd=repo / resolve(step.get("working-directory", "."), known),
            env=env | own,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
        )
        log.append(f"$ {step['run']}\n{done.stdout}")
        if done.returncode:
            return False
        # What a step writes to these files is for the steps after it.
        env |= dict(line.split("=", 1) for line in files["GITHUB_ENV"].read_text().splitlines())
        for line in files["GITHUB_PATH"].read_text().splitlines():
            env["PATH"] = line + os.pathsep + env["PATH"]
        files["GITHUB_ENV"].write_text("")
        files["GITHUB_PATH"].write_text("")
    return True


def expressions(repo: Path, temp: Path, tag: str) -> dict[str, str]:
    return {
        "github.event.release.tag_name": tag,
        "github.ref_name": tag,
        "github.ref": f"refs/tags/{tag}",
        "github.workspace": str(repo),
        "runner.temp": str(temp),
    }


def artifact(repo: Path, temp: Path, tag: str) -> list[str]:
    """The names of the files that upload-artifact would take. It leaves out hidden files."""
    [inputs] = using(workflow()["jobs"]["build"], "actions/upload-artifact")
    found: set[Path] = set()
    for pattern in resolve(inputs["path"], expressions(repo, temp, tag)).split():
        base = Path(pattern).anchor or str(repo)
        for path in Path(base).glob(str(Path(pattern).relative_to(Path(pattern).anchor))):
            found |= {path} if path.is_file() else {each for each in path.rglob("*")}
    return sorted(path.name for path in found if path.is_file() and path.name[0] != ".")


@lru_cache  # the build that passes is the control of every other test
def build(tag: str = TAG, edits: tuple[tuple[str, str, str], ...] = ()) -> Built:
    workflow()
    log: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        # Resolved, because macOS reaches its temp folder through a symlink.
        repo, temp = Path(folder).resolve() / "repo", Path(folder).resolve() / "temp"
        temp.mkdir()
        skip = shutil.ignore_patterns(".git", ".venv", ".claude", "dist", "__pycache__", ".*_cache")
        shutil.copytree(ROOT, repo, ignore=skip)
        for name, old, new in edits:
            text = (repo / name).read_text(encoding="utf-8")
            assert old in text, f"{name}: {old}"
            (repo / name).write_text(text.replace(old, new), encoding="utf-8")
        passed = steps_pass(repo, temp, tag, log)
        return Built(passed, "\n".join(log), artifact(repo, temp, tag) if passed else [])


@pytest.mark.slow
def test_build_passes_for_the_matching_tag():
    done = build()
    assert done.passed, done.log
    wheel, sdist = f"agenttrial_ai-{VERSION}-py3-none-any.whl", f"agenttrial_ai-{VERSION}.tar.gz"
    assert done.artifact == [wheel, sdist]


@pytest.mark.slow
@pytest.mark.parametrize(
    "tag",
    [
        pytest.param("v9.9.9", id="other version"),
        pytest.param(VERSION, id="no v"),
        pytest.param("", id="empty"),
        pytest.param(f"{TAG}0", id="only starts with the version"),
        pytest.param(f"x{TAG}", id="only ends with the version"),
    ],
)
def test_build_fails_for_another_tag(tag: str):
    assert build().passed, build().log
    done = build(tag)
    assert not done.passed, done.log


PYPROJECT = f'version = "{VERSION}"'
LOCK = f'name = "agenttrial-ai"\nversion = "{VERSION}"'
COMMAND = 'agenttrial = "agenttrial.cli:app"'
WHEEL = "[tool.hatch.build.targets.wheel]\n"


@pytest.mark.slow
@pytest.mark.parametrize(
    "edits",
    [
        pytest.param(
            (("src/agenttrial/__init__.py", f'"{VERSION}"', '"9.9.9"'),),
            id="__version__ differs",
        ),
        pytest.param(
            (
                ("pyproject.toml", PYPROJECT, 'version = "9.9.9"'),
                ("uv.lock", LOCK, LOCK.replace(VERSION, "9.9.9")),
            ),
            id="package version differs",
        ),
        # These two work in the checkout, so only a test of the installed wheel finds them.
        pytest.param(
            (("pyproject.toml", WHEEL, f'{WHEEL}exclude = ["/src/agenttrial/verdict"]\n'),),
            id="wheel lacks a module",
        ),
        pytest.param(
            (("pyproject.toml", COMMAND, COMMAND.replace(":app", ":missing")),),
            id="command is broken",
        ),
    ],
)
def test_build_fails_for_a_bad_package(edits: tuple[tuple[str, str, str], ...]):
    assert build().passed, build().log
    done = build(edits=edits)
    assert not done.passed, done.log
