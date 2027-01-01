"""Looking up and loading an agent, beyond what the acceptance tests cover."""

import asyncio
import os
import sys
from collections.abc import Iterator
from importlib.machinery import ModuleSpec
from importlib.util import spec_from_file_location
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agenttrial.cli import app
from agenttrial.cli.agents import load_agent, parse_reference
from agenttrial.cli.text import (
    CliError,
    forgetting_keys,
    known_keys,
    learn_keys,
    redact,
    redact_conversation,
)

AGENT = """\
import agenttrial

@agenttrial.agent(version={name!r})
async def bot(messages):
    return "hi"
"""


@pytest.fixture(autouse=True)
def restored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Loading changes the process it happens in. Here that is pytest's."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.chdir(tmp_path)
    path, modules = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        if str(tmp_path.resolve()) in str(getattr(sys.modules[name], "__file__", "")):
            del sys.modules[name]


def write(file: str, version: str = "one") -> str:
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(AGENT.format(name=version))
    return f"{file}:bot"


def load(reference: str):
    return load_agent(parse_reference(reference, Path.cwd()))


def test_file_named_like_a_standard_module():
    assert load(write("json.py")).version == "one"
    import json

    assert not hasattr(json, "bot")


def test_module_that_is_not_the_expected_file():
    write("elsewhere/atx_bot.py")
    sys.path.append("elsewhere")
    __import__("atx_bot")  # loaded before, and then shadowed
    write("atx_bot.py")
    with pytest.raises(CliError, match="Another module has this name"):
        load("atx_bot:bot")


def test_looking_up_executes_nothing():
    Path("atx_package").mkdir()
    Path("atx_package/__init__.py").write_text("raise RuntimeError('executed')")
    Path("atx_package/bot.py").write_text("raise RuntimeError('executed')")
    found = parse_reference("atx_package.bot:bot", Path.cwd())
    assert found.file == str(Path("atx_package/bot.py").resolve())


def test_import_finder_of_the_command_does_not_reach_the_process(
    monkeypatch: pytest.MonkeyPatch,
):
    file = Path(write("elsewhere/real.py").removesuffix(":bot")).resolve()

    class Finder:
        def find_spec(self, name: str, path: object, target: object = None) -> ModuleSpec | None:
            return spec_from_file_location(name, file) if name == "atx_hidden" else None

    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, Finder()])
    write("agent.py", "two")
    Path("tests.yaml").write_text(
        "suite: s\ntests:\n  - {id: t, input: hi, expect: {reply_contains: [hi]}}\n"
    )
    done = CliRunner().invoke(app, ["run", "--old", "atx_hidden:bot", "--new", "agent.py:bot"])
    assert done.exit_code == 2
    assert "cannot import" in done.stderr


def test_key_set_during_a_run_is_hidden_even_after_it_is_gone(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ATX_API_KEY", raising=False)
    agent = load(write("agent.py"))
    # The process of the version knows the key, and only for as long as it is set.
    with forgetting_keys():
        monkeypatch.setenv("ATX_API_KEY", "value-123456")
        said = asyncio.run(agent.run([{"role": "user", "text": "got value-123456"}]))
        said.turns[-1].text = "got value-123456"
        keys = known_keys()
        monkeypatch.delenv("ATX_API_KEY")
        assert "ATX_API_KEY" not in os.environ
    # The command, which never had it in its environment.
    with forgetting_keys():
        learn_keys(keys)
        assert redact_conversation(said).turns[-1].text == "got [redacted]"
        assert said.turns[-1].text == "got value-123456"  # what is scored stays
        assert redact("got value-123456") == "got [redacted]"
    assert redact("got value-123456") == "got value-123456"
