"""Find the old and the new agent from `path/to/file.py:attr` or `package.module:attr`.

Both belong to one project. Python keeps one module per name in a process, so the new
version of a second checkout would get the old one's `prompts`, and we would silently
compare a version with itself. Until each version runs in a process of its own (#24),
that is refused.

Checked:

- Old and new are in one file, or in two files of one directory, also behind symlinks.
  This is looked up before anything is executed, and verified after loading. A module
  that only a custom import finder knows can't be looked up, so it is checked after.
- One file is loaded once. It is plain Python, and nothing else is checked.
- Two files are loaded from the same start directory and sys.path. Refused before any
  call: either changes an environment variable, they add different project directories
  to sys.path, or they leave different current directories.

Modules stay loaded during the runs. At the end os.environ, sys.path and the current
directory are as before.

Not checked, so the two versions may silently share code or settings:

- An agent file that adds a path to sys.path, imports and removes it again, or that
  only moves or removes entries.
- A variable that is set and removed again while loading. A key among these is also
  not known, so not hidden.
- One file that imports from two checkouts itself, say two packages of the same name.
- What happens during the runs, such as a change of directory or of a variable.
- What installed packages and PYTHONPATH bring in, such as another copy of the project.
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
_INSTALLED = {"site-packages", "dist-packages"}


class _Reference(NamedTuple):
    text: str
    module: Path | str  # a file, or a module name
    attr: str
    directory: Path  # where it is imported from
    file: Path | None  # what will be executed, if that can be told without importing


class _Loaded(NamedTuple):
    agent: AgentRun
    directory: Path  # of the agent's file
    changed: set[str]  # environment variables
    added: list[Path]  # project directories on sys.path
    path: list[str]
    cwd: str


@contextlib.contextmanager
def loaded_agents(
    old: str, new: str, *, old_base: Path, new_base: Path
) -> Iterator[tuple[AgentRun, AgentRun]]:
    """The old and the new agent. `*_base` is where a module name is looked up."""
    first, second = _reference(old, old_base), _reference(new, new_base)
    if first.file and second.file:
        one_file = _same(first.file, second.file)
        if not _same(first.file.parent, second.file.parent):
            raise _two_checkouts(f"The agents are in {first.file.parent} and {second.file.parent}.")
    else:
        one_file = first.module == second.module
    environment, path, cwd = dict(os.environ), list(sys.path), os.getcwd()
    remember_keys()
    try:
        if one_file:
            module = _load(first)
            yield _agent(first, module), _agent(second, module)
        else:
            yield _load_two(first, second)
    finally:
        remember_keys()  # set during the runs, and an error may still be printed
        _set_environ(environment)
        sys.path[:] = path
        os.chdir(cwd)


def _load_two(old: _Reference, new: _Reference) -> tuple[AgentRun, AgentRun]:
    """Load two files, and refuse if that left anything that would mix the versions."""
    path, cwd = list(sys.path), os.getcwd()
    loaded: list[_Loaded] = []
    for reference in (old, new):
        sys.path[:] = path
        os.chdir(cwd)
        environment = dict(os.environ)
        module = _load(reference)
        agent = _agent(reference, module)
        directory = Path(os.path.realpath(module.__file__ or "")).parent
        loaded.append(
            _Loaded(
                agent,
                directory,
                _changed(environment, os.environ),
                _added([str(reference.directory), *path], directory),
                list(sys.path),
                os.getcwd(),
            )
        )
    first, second = loaded
    if not _same(first.directory, second.directory):
        raise _two_checkouts(f"The agents are in {first.directory} and {second.directory}.")
    if names := sorted(first.changed | second.changed):
        # Names only: a value may be a key.
        raise CliError(
            f"loading old and new changed environment variables: {', '.join(names)}. With two "
            "files a version could get the other's values. Put both agents in one file."
        )
    if first.added != second.added:
        adds = " and ".join(", ".join(map(str, side.added)) or "nothing" for side in loaded)
        raise _two_checkouts(f"Old and new add to sys.path: {adds}.")
    if first.cwd != second.cwd:
        raise CliError(
            f"old and new leave different current directories, {first.cwd} and {second.cwd}, "
            "and the runs can only have one. Don't change it while loading."
        )
    sys.path.extend([entry for entry in first.path if entry not in sys.path])
    return first.agent, second.agent


def _two_checkouts(detail: str) -> CliError:
    return CliError(f"{_TWO_CHECKOUTS} {detail}")


def _same(a: Path | str, b: Path | str) -> bool:
    """One file or directory, however it is spelled."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a) == os.path.realpath(b)


def _changed(before: Mapping[str, str], now: Mapping[str, str]) -> set[str]:
    return {name for name in {*before, *now} if before.get(name) != now.get(name)}


def _added(before: list[str], directory: Path) -> list[Path]:
    """The directories that are new on sys.path and could hold another version of the code."""
    rest = list(before)
    found: dict[Path, None] = {}  # in order: it decides which module wins
    for entry in sys.path:
        if entry in rest:
            rest.remove(entry)  # one for one: a second copy in front is an addition too
            continue
        path = Path(os.path.realpath(entry))
        # The agent's own directory and those above it are the same for both.
        if not (_INSTALLED & set(path.parts) or directory.is_relative_to(path)):
            found[path] = None
    return list(found)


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
    if file is not None and source is not None and not _same(source, file):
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
