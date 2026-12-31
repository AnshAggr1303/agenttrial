"""Loading the two agents, beyond what the acceptance tests cover."""

import os
import sys
from collections.abc import Iterator
from importlib.machinery import ModuleSpec
from importlib.util import spec_from_file_location
from pathlib import Path

import pytest

from agenttrial.cli.agents import loaded_agents
from agenttrial.cli.text import CliError, forgetting_keys, redact

AGENT = """\
import os
import sys
from pathlib import Path

import agenttrial

HERE = Path(__file__).parent
{setup}

@agenttrial.agent(version={name!r})
async def bot(messages):
    return "hi"
"""


@pytest.fixture(autouse=True)
def restored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.chdir(tmp_path)
    path, modules = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        del sys.modules[name]


def write(file: str, setup: str = "") -> str:
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(AGENT.format(setup=setup, name=file))
    return f"{file}:bot"


def refusal(old: str, new: str) -> str:
    loading = loaded_agents(old, new, old_base=Path.cwd(), new_base=Path.cwd())
    with pytest.raises(CliError) as error, loading:
        pass
    return str(error.value)


def test_file_named_like_a_standard_module():
    reference = write("json.py")
    with loaded_agents(reference, reference, old_base=Path.cwd(), new_base=Path.cwd()) as agents:
        assert agents[0] is agents[1]
    import json

    assert not hasattr(json, "bot")


def test_key_set_during_the_runs_stays_hidden(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ATX_API_KEY", raising=False)
    reference = write("agent.py")
    # An error from the runs is only printed once the environment has been restored.
    with forgetting_keys():
        with loaded_agents(reference, reference, old_base=Path.cwd(), new_base=Path.cwd()):
            os.environ["ATX_API_KEY"] = "value-123456"
        assert "ATX_API_KEY" not in os.environ
        assert redact("got value-123456") == "got [redacted]"


def test_module_that_is_not_the_expected_file():
    write("elsewhere/atx_bot.py")
    sys.path.append("elsewhere")
    __import__("atx_bot")  # loaded before the command, and then shadowed
    write("atx_bot.py")
    assert "Another module has this name" in refusal("atx_bot:bot", "atx_bot:bot")


@pytest.fixture
def hidden(monkeypatch: pytest.MonkeyPatch) -> str:
    """A module name that only a custom finder knows, for `elsewhere/real.py`."""
    file = Path(write("elsewhere/real.py").removesuffix(":bot")).resolve()

    class Finder:
        def find_spec(self, name: str, path: object, target: object = None) -> ModuleSpec | None:
            return spec_from_file_location(name, file) if name == "atx_hidden" else None

    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, Finder()])
    return "atx_hidden:bot"


def test_finder_module_is_checked_after_loading(hidden: str):
    assert "#24" in refusal(write("old.py"), hidden)
    assert "#24" in refusal(hidden, "old.py:bot")


def test_finder_module_may_be_the_other_file(hidden: str):
    file = "elsewhere/real.py:bot"
    for old, new in ((hidden, file), (file, hidden)):
        with loaded_agents(old, new, old_base=Path.cwd(), new_base=Path.cwd()) as agents:
            assert agents[0] is agents[1]
