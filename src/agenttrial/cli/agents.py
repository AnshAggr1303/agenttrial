"""Find the old and the new agent from `path/to/file.py:attr` or `package.module:attr`.

The two may come from two checkouts of one project, where every module has the same
name. Python keeps modules by name in sys.modules, so without care the new agent would
get the old one's `tools` or `prompts`, and we would silently compare a version with
itself. So when the directories differ, the modules that came from them are forgotten
before and after each load, and neither directory stays in sys.path: a late import may
fail, but it can't return the other version's module. Each agent keeps its own modules,
because its globals still point at them.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from agenttrial.adapters.sdk import AgentRun
from agenttrial.cli.config import is_file
from agenttrial.cli.text import CliError


def load_agents(old: str, new: str, *, old_base: Path, new_base: Path) -> tuple[AgentRun, AgentRun]:
    """Import both agents. `*_base` is where a module name is looked up."""
    refs = [(old, *_split(old, old_base)), (new, *_split(new, new_base))]
    directories = [directory for *_, directory in refs]
    isolate = directories[0] != directories[1]
    files: dict[Path, ModuleType] = {}  # one file named twice is run once
    agents = []
    for (reference, module, attr, directory), other in zip(
        refs, reversed(directories), strict=True
    ):
        if isolate:
            _forget_modules(directories)
            _forget_paths([other], keep=directory)
        agents.append(_load(reference, module, attr, directory, files))
    if isolate:
        _forget_modules(directories)
        _forget_paths(directories)
    return agents[0], agents[1]


def _split(reference: str, base: Path) -> tuple[Path | str, str, Path]:
    """The file or module name, the attribute, and the directory it is imported from."""
    module, _, attr = reference.rpartition(":")
    if not module or not attr:
        raise CliError(
            f"{reference!r}: expected path/to/file.py:attr or package.module:attr, "
            "naming an agent made with @agenttrial.agent"
        )
    if is_file(reference):
        file = Path(os.path.realpath(module))
        return file, attr, file.parent
    return module, attr, Path(os.path.realpath(base))


def _load(
    reference: str, module: Path | str, attr: str, directory: Path, files: dict[Path, ModuleType]
) -> AgentRun:
    if isinstance(module, Path) and not module.is_file():
        raise CliError(f"{reference}: no such file: {module}")
    # For its sibling modules, like `python file.py` would.
    sys.path.insert(0, str(directory))
    importlib.invalidate_caches()
    try:
        if isinstance(module, str):
            loaded = importlib.import_module(module)
        elif module in files:
            loaded = files[module]
        else:
            loaded = files[module] = _import_file(module)
        missing = object()
        found = getattr(loaded, attr, missing)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # also SystemExit: the agent's code must not end us
        raise CliError(f"{reference}: cannot import: {type(exc).__name__}: {exc}") from None
    if found is missing:
        raise CliError(f"{reference}: there is no {attr!r} in {module}")
    if not isinstance(found, AgentRun):
        kind = "None" if found is None else f"a {type(found).__name__}"
        raise CliError(f"{reference}: found {kind}, not an agent made with @agenttrial.agent")
    return found


def _import_file(file: Path) -> ModuleType:
    name = file.stem
    taken = sys.modules.get(name)
    # Another module of this name must stay what it is, so ours gets a name of its own.
    other = taken is not None and _source(taken) != str(file)
    if other or not name.isidentifier() or name in sys.stdlib_module_names:
        name = f"_agenttrial_{hashlib.sha256(str(file).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None:
        raise ImportError(f"{file} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while it runs
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _source(module: ModuleType) -> str:
    return os.path.realpath(getattr(module, "__file__", None) or "")


def _installed(path: Path, directories: list[Path]) -> bool:
    """True for the standard library and installed packages, also in a .venv inside."""
    if {"site-packages", "dist-packages"} & set(path.parts):
        return True
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix):
        root = Path(os.path.realpath(prefix))
        # A prefix that holds the whole checkout says nothing about its files.
        if path.is_relative_to(root) and not any(d.is_relative_to(root) for d in directories):
            return True
    return False


def _comes_from(location: str, directories: list[Path]) -> bool:
    path = Path(os.path.realpath(location or "."))
    return any(path.is_relative_to(d) for d in directories) and not _installed(path, directories)


def _forget_modules(directories: list[Path]) -> None:
    for name, module in list(sys.modules.items()):
        if name == "__main__" or name.partition(".")[0] == "agenttrial":
            continue
        try:
            file = getattr(module, "__file__", None)
            # A package without __init__.py only has a __path__.
            locations = [file] if file else list(getattr(module, "__path__", []))
            found = any(_comes_from(location, directories) for location in locations)
        except Exception:  # an odd module object: not from a checkout
            continue
        if found:
            del sys.modules[name]


def _forget_paths(directories: list[Path], *, keep: Path | None = None) -> None:
    def stays(entry: str) -> bool:
        if keep is not None and Path(os.path.realpath(entry or ".")).is_relative_to(keep):
            return True
        return not _comes_from(entry, directories)

    sys.path[:] = [entry for entry in sys.path if stays(entry)]
