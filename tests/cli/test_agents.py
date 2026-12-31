"""Module isolation between two checkouts, beyond what the acceptance tests cover."""

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from agenttrial.cli.agents import loaded_agents
from agenttrial.cli.text import forgetting_keys, redact

AGENT = """\
import agenttrial
{imports}

@agenttrial.agent(version={name!r})
async def bot(messages):
    return ANSWER
"""


@pytest.fixture(autouse=True)
def restored(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    path, modules = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        del sys.modules[name]


def checkout(root: Path, name: str, imports: str, files: dict[str, str]) -> str:
    directory = root / name
    for file, text in {**files, "agent.py": AGENT.format(imports=imports, name=name)}.items():
        (directory / file).parent.mkdir(parents=True, exist_ok=True)
        (directory / file).write_text(text.replace("NAME", name))
    return f"{directory / 'agent.py'}:bot"


def load(tmp_path: Path, imports: str, files: dict[str, str]) -> list[str]:
    old, new = (checkout(tmp_path, name, imports, files) for name in ("base", "head"))
    with loaded_agents(old, new, old_base=tmp_path, new_base=tmp_path) as found:
        agents = found.old, found.new
        return [agent.__wrapped__.__globals__["ANSWER"] for agent in agents]  # type: ignore[attr-defined]


def test_package_without_init(tmp_path: Path):
    files = {"parts/answer.py": "ANSWER = 'NAME'"}
    assert load(tmp_path, "from parts.answer import ANSWER", files) == ["base", "head"]


def test_sys_path_set_by_the_agent_does_not_leak(tmp_path: Path):
    imports = (
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).parent / 'src'))\nfrom lib import ANSWER"
    )
    assert load(tmp_path, imports, {"src/lib.py": "ANSWER = 'NAME'"}) == ["base", "head"]
    assert not [entry for entry in sys.path if entry.startswith(str(tmp_path.resolve()))]


def test_installed_packages_inside_a_checkout_are_left_alone(tmp_path: Path):
    site = tmp_path / "base" / ".venv" / "site-packages"
    site.mkdir(parents=True)
    (site / "installed_thing.py").write_text("ANSWER = 'installed'")
    sys.path.append(str(site))
    imports = "from installed_thing import ANSWER"
    assert load(tmp_path, imports, {}) == ["installed", "installed"]
    assert "installed_thing" in sys.modules
    assert str(site) in sys.path


def test_file_named_like_a_standard_module(tmp_path: Path):
    (tmp_path / "json.py").write_text(AGENT.format(imports="ANSWER = 1", name="one"))
    reference = f"{tmp_path / 'json.py'}:bot"
    with loaded_agents(reference, reference, old_base=tmp_path, new_base=tmp_path) as found:
        assert found.old is found.new
    import json

    assert not hasattr(json, "bot")


def test_key_set_during_the_runs_stays_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ATX_API_KEY", raising=False)
    old, new = (checkout(tmp_path, name, "ANSWER = 'x'", {}) for name in ("base", "head"))
    # An error from the runs is only printed once the environment has been restored.
    with forgetting_keys():
        with loaded_agents(old, new, old_base=tmp_path, new_base=tmp_path):
            os.environ["ATX_API_KEY"] = "value-123456"
        assert "ATX_API_KEY" not in os.environ
        assert redact("got value-123456") == "got [redacted]"
