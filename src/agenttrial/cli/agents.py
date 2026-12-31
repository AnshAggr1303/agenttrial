"""Find the old and the new agent from `path/to/file.py:attr` or `package.module:attr`.

Both must be in one file. Python keeps one module per name in a process, so a second file
could get the first one's `prompts`, and we would silently compare a version with itself.
Until each version runs in a process of its own (#24), two files are refused.

Checked: both references lead to one file in one directory (symlinks resolved; a hard link in
another directory would import other modules), looked up before anything is executed and
verified after loading. A module that only a custom import finder knows can't be looked up,
so it is checked after. That file is loaded once, as plain Python.
At the end os.environ, sys.path and the current directory are as before.

Not checked: what that one file does. Its two agents share the process, so a module-level
setting, an environment variable or two modules of one name can make them behave the same.
The run warns if they did in every run.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Iterator, Mapping
from importlib.machinery import PathFinder
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

from agenttrial.adapters.sdk import AgentRun
from agenttrial.cli.config import is_file
from agenttrial.cli.text import CliError, remember_keys

_TWO_CHECKOUTS = (
    "Comparing two checkouts isn't supported yet (#24). Put both versions in one project, "
    "e.g. two @agenttrial.agent objects with different prompts or models."
)
_ONE_FILE = (
    "old and new must be in one file until each version runs in a process of its own (#24). "
    "Write one file that imports both agents, and take --old and --new from it."
)


class _Reference(NamedTuple):
    text: str
    module: Path | str  # a file, or a module name
    attr: str
    directory: Path  # where it is imported from
    file: Path | None  # what will be executed, if that can be told without importing


@contextlib.contextmanager
def loaded_agents(
    old: str, new: str, *, old_base: Path, new_base: Path
) -> Iterator[tuple[AgentRun, AgentRun]]:
    """The old and the new agent. `*_base` is where a module name is looked up."""
    first, second = _reference(old, old_base), _reference(new, new_base)
    environment, path, cwd = dict(os.environ), list(sys.path), os.getcwd()
    remember_keys()
    try:
        module = _load_one(first, second)
        yield _agent(first, module), _agent(second, module)
    finally:
        remember_keys()  # set during the runs, and an error may still be printed
        _set_environ(environment)
        sys.path[:] = path
        os.chdir(cwd)


def _load_one(old: _Reference, new: _Reference) -> ModuleType:
    """The module that holds both agents. Two files are refused."""
    if old.file and new.file:
        if not _same_file(old.file, new.file):  # nothing has been executed yet
            raise _two_files(old.file, new.file)
        return _load(old)
    if not old.file and not new.file and not _same(old.directory, new.directory):
        raise _two_checkouts(
            f"Only a custom import finder may know {old.module} and {new.module}, and they are "
            f"looked up in {old.directory} and {new.directory}."
        )
    # A reference that can't be looked up is loaded first: the other file is not executed
    # unless that turns out to be it.
    first, second = (new, old) if old.file else (old, new)
    module = _load(first)
    source = getattr(module, "__file__", None)
    if second.file:
        if source is None:
            raise CliError(_ONE_FILE)
        if not _same_file(source, second.file):
            raise _two_files(Path(os.path.realpath(source)), second.file)
    elif second.module != first.module and _load(second) is not module:
        raise CliError(_ONE_FILE)
    return module


def _two_files(a: Path, b: Path) -> CliError:
    if not _same(a.parent, b.parent):
        return _two_checkouts(f"The agents are in {a.parent} and {b.parent}.")
    return CliError(f"{_ONE_FILE} The agents are in {a} and {b}.")


def _two_checkouts(detail: str) -> CliError:
    return CliError(f"{_TWO_CHECKOUTS} {detail}")


def _same(a: Path | str, b: Path | str) -> bool:
    """One file or directory, however it is spelled."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a) == os.path.realpath(b)


def _same_file(a: Path | str, b: Path | str) -> bool:
    """One file, in one directory. A hard link elsewhere would import other modules."""
    a, b = Path(os.path.realpath(a)), Path(os.path.realpath(b))
    return _same(a, b) and _same(a.parent, b.parent)


def _set_environ(values: Mapping[str, str]) -> None:
    """In place: an agent may hold `os.environ` itself, by `from os import environ`."""
    for name in set(os.environ) - set(values):
        del os.environ[name]
    os.environ.update({n: v for n, v in values.items() if os.environ.get(n) != v})


def _reference(text: str, base: Path) -> _Reference:
    module, _, attr = text.rpartition(":")
    if not module or not attr:
        raise CliError(
            f"{text!r}: expected path/to/file.py:attr or package.module:attr, "
            "naming an agent made with @agenttrial.agent"
        )
    if is_file(text):
        file = Path(os.path.realpath(module))
        if not file.is_file():
            raise CliError(f"{text}: no such file: {file}")
        return _Reference(text, file, attr, file.parent, file)
    directory = Path(os.path.realpath(base))
    return _Reference(text, module, attr, directory, _find(module, directory))


def _find(module: str, directory: Path) -> Path | None:
    """The file that importing this name would execute, without executing any package."""
    importlib.invalidate_caches()
    search = [str(directory), *sys.path]
    parts = module.split(".")
    if not all(parts):
        return None
    spec = None
    for part in parts:
        # The last part alone: for a dotted name Python wants the parents imported.
        spec = PathFinder.find_spec(part, search)
        if spec is None:
            return None
        search = list(spec.submodule_search_locations or [])
    found = spec.origin if spec and spec.has_location else None
    return Path(os.path.realpath(found)) if found else None


def _load(reference: _Reference) -> ModuleType:
    text, module, _, directory, file = reference
    # For its sibling modules, like `python file.py` would.
    sys.path.insert(0, str(directory))
    importlib.invalidate_caches()
    try:
        if isinstance(module, str):
            loaded = importlib.import_module(module)
        else:
            loaded = _import_file(module)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # also SystemExit: the agent's code must not end us
        raise _cannot_import(text, exc) from None
    finally:
        remember_keys()  # also for the message if it failed
    source = getattr(loaded, "__file__", None)
    if file is not None and (source is None or not _same_file(source, file)):
        raise CliError(f"{text}: imported {source}, not {file}. Another module has this name.")
    return loaded


def _cannot_import(reference: str, exc: BaseException) -> CliError:
    return CliError(f"{reference}: cannot import: {type(exc).__name__}: {exc}")


def _agent(reference: _Reference, module: ModuleType) -> AgentRun:
    text = reference.text
    missing = object()
    try:
        found = getattr(module, reference.attr, missing)  # may run a module's __getattr__
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        raise _cannot_import(text, exc) from None
    finally:
        remember_keys()
    if found is missing:
        raise CliError(f"{text}: there is no {reference.attr!r} in {reference.module}")
    if not isinstance(found, AgentRun):
        kind = "None" if found is None else f"a {type(found).__name__}"
        raise CliError(f"{text}: found {kind}, not an agent made with @agenttrial.agent")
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
