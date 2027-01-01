"""The command with standard descriptors closed from the start, as with `2>&-`."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")

# It prints and writes in every way, and fails if a standard descriptor is not there.
AGENTS = """\
import os, subprocess, sys

import agenttrial

def noisy():
    print("to stdout")
    print("to stderr", file=sys.stderr)
    os.write(1, b"to 1\\n")
    os.write(2, b"to 2\\n")
    code = "import os; os.fstat(0); os.write(1, b'child 1'); os.write(2, b'child 2')"
    subprocess.run([sys.executable, "-c", code], check=True)

@agenttrial.agent(version="one")
async def old(messages):
    noisy()
    return "good"

@agenttrial.agent(version="two")
async def new(messages):
    noisy()
    return "bad"

@agenttrial.agent(version="three")
async def same(messages):
    noisy()
    return "good"
"""
SUITE = """\
suite: small
tests:
  - {id: hard, input: hi, runs: 6, expect: {reply_contains: [good]}}
"""


def command(folder: Path, closed: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    (folder / "closed_agents.py").write_text(AGENTS)
    (folder / "tests.yaml").write_text(SUITE)
    main = "from agenttrial.cli import app; app(prog_name='agenttrial')"
    # The shell closes them: subprocess can't.
    shell = ["sh", "-c", f'exec "$@" {closed}', "sh", sys.executable, "-c", main]
    return subprocess.run(
        [*shell, *arguments], cwd=folder, capture_output=True, text=True, timeout=60
    )


def assert_no_noise(stdout: str):
    for noise in ("to stdout", "to stderr", "to 1\n", "to 2\n", "child"):
        assert noise not in stdout


def run(folder: Path, closed: str, new: str, *more: str) -> subprocess.CompletedProcess[str]:
    agents = ("--old", "closed_agents.py:old", "--new", f"closed_agents.py:{new}")
    return command(folder, closed, "run", *agents, *more)


@pytest.mark.parametrize(("new", "code"), [("new", 1), ("same", 0)])
def test_the_verdict_with_stderr_closed(tmp_path: Path, new: str, code: int):
    done = run(tmp_path, "2>&-", new, "--json", "r.json")
    assert done.returncode == code, done.stdout
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["exit_code"] == code
    assert report["tests"][0]["scores"]["old"]["passes"] == 6  # no run errored
    assert f"exit {code}: " in done.stdout
    assert_no_noise(done.stdout)


def test_a_json_report_on_stdout_holds_nothing_else(tmp_path: Path):
    done = run(tmp_path, "2>&-", "new", "--json", "-")
    assert done.returncode == 1, done.stdout
    assert json.loads(done.stdout)["exit_code"] == 1


@pytest.mark.parametrize("closed", [">&- 2>&-", "<&- 2>&-", "<&- >&- 2>&-"])
def test_several_descriptors_closed(tmp_path: Path, closed: str):
    done = run(tmp_path, closed, "new", "--json", "r.json")
    assert done.returncode == 1, done.stdout
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["tests"][0]["scores"]["old"]["passes"] == 6
    assert_no_noise(done.stdout)


def test_a_loading_error_with_stderr_closed(tmp_path: Path):
    done = run(tmp_path, "2>&-", "missing")
    assert (done.returncode, done.stdout) == (2, "")


def test_a_usage_error_is_not_printed_to_stdout(tmp_path: Path):
    done = command(tmp_path, "2>&-", "run", "--no-such-option")
    assert (done.returncode, done.stdout) == (2, "")
