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
    old, new = write("old.py"), write("new.py")
    # An error from the runs is only printed once the environment has been restored.
    with forgetting_keys():
        with loaded_agents(old, new, old_base=Path.cwd(), new_base=Path.cwd()):
            os.environ["ATX_API_KEY"] = "value-123456"
        assert "ATX_API_KEY" not in os.environ
        assert redact("got value-123456") == "got [redacted]"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # Which module wins depends on the order.
        ("sys.path[:0] = ['a', 'b']", "sys.path[:0] = ['b', 'a']"),
        # A second copy in front counts, though the entry was there already.
        ("sys.path.insert(0, str(HERE / 'a'))", "sys.path.insert(0, str(HERE / 'b'))"),
    ],
    ids=["order", "already on the path"],
)
def test_different_paths_are_refused(old: str, new: str):
    sys.path.extend(str(Path.cwd() / name) for name in ("a", "b"))
    assert "#24" in refusal(write("old.py", old), write("new.py", new))


def test_module_that_is_not_the_expected_file():
    write("elsewhere/atx_bot.py")
    sys.path.append("elsewhere")
    __import__("atx_bot")  # loaded before the command, and then shadowed
    write("atx_bot.py")
    assert "Another module has this name" in refusal("atx_bot:bot", "atx_bot:bot")


def test_module_that_only_a_finder_knows_is_checked_after_loading():
    write("elsewhere/real.py")

    class Finder:
        def find_spec(self, name: str, path: object, target: object = None) -> ModuleSpec | None:
            if name != "atx_hidden":
                return None
            return spec_from_file_location(name, Path("elsewhere/real.py").resolve())

    finder = Finder()
    sys.meta_path.append(finder)
    try:
        assert "#24" in refusal(write("old.py"), "atx_hidden:bot")
    finally:
        sys.meta_path.remove(finder)
