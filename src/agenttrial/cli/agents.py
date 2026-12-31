"""An agent reference, `path/to/file.py:attr` or `package.module:attr`.

The command only looks a reference up (nothing is executed). The process of its
version loads it: see `worker`.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

from agenttrial.adapters.sdk import AgentRun
from agenttrial.cli.config import is_file
from agenttrial.cli.text import CliError, remember_keys


class Reference(NamedTuple):
    text: str  # as the user wrote it
    module: str  # a module name, or the full path of a file
    attr: str
    directory: str  # where it is imported from
    file: str | None  # what will be executed, if that can be told without importing


def parse_reference(text: str, base: Path) -> Reference:
    """`base` is where a module name is looked up."""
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
        return Reference(text, str(file), attr, str(file.parent), str(file))
    directory = Path(os.path.realpath(base))
    return Reference(text, module, attr, str(directory), _find(module, directory))


def _find(module: str, directory: Path) -> str | None:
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
    return os.path.realpath(found) if found else None


def load_agent(reference: Reference) -> AgentRun:
    """Import the module and take the agent from it. This executes the user's code."""
    text = reference.text
    module = _load(reference)
    missing = object()
    try:
        found = getattr(module, reference.attr, missing)  # may run a module's __getattr__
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


def _load(reference: Reference) -> ModuleType:
    text, module, _, directory, file = reference
    # For its sibling modules, like `python file.py` would.
    sys.path.insert(0, directory)
    importlib.invalidate_caches()
    try:
        in_file = is_file(text)
        loaded = _import_file(Path(module)) if in_file else importlib.import_module(module)
    except BaseException as exc:  # also SystemExit and KeyboardInterrupt, raised by the file
        raise _cannot_import(text, exc) from None
    finally:
        remember_keys()  # also for the message if it failed
    source = getattr(loaded, "__file__", None)
    # What was looked up decided where this process starts, so it must be that file.
    if file is not None and (source is None or os.path.realpath(source) != file):
        raise CliError(f"{text}: imported {source}, not {file}. Another module has this name.")
    return loaded


def _cannot_import(reference: str, exc: BaseException) -> CliError:
    return CliError(f"{reference}: cannot import: {type(exc).__name__}: {exc}")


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
