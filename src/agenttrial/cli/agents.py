"""Find the old and the new agent from `path/to/file.py:attr` or `package.module:attr`.

The two usually come from two checkouts of one project, where every module has the same
name. Python keeps modules by name, so without care the new agent would get the old one's
`prompts`, and we would silently compare a version with itself.

A checkout is an agent's file path without the ending both share (old/bots/agent.py and
new/bots/agent.py: old/ and new/). If the file names differ, it is the path up to the
first part that differs.

Environment variables: each agent is loaded with those the command started with. The runs
share `os.environ` with the changes of both, new's where both changed a variable, and a
warning names the variables whose changes differ. Afterwards it is as before. The keys each
agent left there while loading are still hidden in what we print and save.

Guaranteed for modules, unless both references name the same file (which is then loaded
once, and its changes to the environment apply):

- Each agent is imported from the same sys.modules and sys.path. Modules it loads that
  are not installed or standard library are dropped again, and so are its changes to
  sys.path. Modules of the checkouts that were loaded before are hidden from both.
- If both agents still loaded the same such file of a checkout, say through PYTHONPATH,
  the command is refused before any call.
- A module of a checkout that is first imported during the runs is warned about.
- Afterwards sys.modules and sys.path are as before, apart from new installed modules.

Not guaranteed:

- Imports during the runs may fail, because sys.path no longer holds what `agent.py` added.
- Installed packages and the standard library are shared, with everything they hold,
  such as a registry that both agents add to. So are the current directory and import hooks.
- An installed package that sets an environment variable when it is imported does so only
  for the version loaded first.
- A variable read during the runs has the shared value, not each version's own.
- A key that `agent.py` sets and removes again while loading is not known, so not hidden.
- Code from outside both checkouts may be shared, rightly or not: a third copy of the
  project in PYTHONPATH, or a module the calling process had loaded.
- Only modules in sys.modules with a file are seen: not code that is run with `exec`,
  nor a module that an agent makes itself and keeps in sys.modules.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import os
import sys
import sysconfig
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from agenttrial.adapters.sdk import AgentRun
from agenttrial.cli.config import is_file
from agenttrial.cli.text import CliError, remember_keys


@dataclass
class Agents:
    old: AgentRun
    new: AgentRun
    # The checkouts' modules that were imported since loading.
    late_imports: Callable[[], list[str]]
    # The environment variables that the two changed differently.
    differing: list[str]


@contextlib.contextmanager
def loaded_agents(old: str, new: str, *, old_base: Path, new_base: Path) -> Iterator[Agents]:
    """Both agents, kept apart while in use. `*_base` is where a module name is looked up."""
    refs = [(old, *_split(old, old_base)), (new, *_split(new, new_base))]
    old_file, new_file = (_file_of(module, directory) for _, module, _, directory in refs)
    isolate = old_file != new_file
    modules = _Modules(_checkouts(old_file, new_file) if isolate else ())
    outer, outer_path = dict(sys.modules), list(sys.path)
    hidden: list[tuple[ModuleType, str, object]] = []
    environment = dict(os.environ)
    remember_keys()
    try:
        hidden = _drop([name for name, module in outer.items() if modules.inside(module)])
        files: dict[Path, ModuleType] = {}  # one file named twice is run once
        agents: list[AgentRun] = []
        loads: list[dict[str, list[Path]]] = []
        changes: list[dict[str, str | None]] = []
        for (reference, module, attr, directory), file in zip(
            refs, (old_file, new_file), strict=True
        ):
            before, path = dict(sys.modules), list(sys.path)
            _set_environ(environment)
            try:
                agents.append(_load(reference, module, attr, directory, file, files))
            finally:
                remember_keys()  # also for the message if it failed
            changes.append(_changes(environment, os.environ))
            if isolate:
                loaded = modules.new_since(before)  # while sys.path is still the agent's
                loads.append(loaded)
                _drop(loaded)
                sys.modules.update({name: before[name] for name in loaded if name in before})
                sys.path[:] = path
        if isolate:
            _refuse_shared(modules, *loads)
        old_changes, new_changes = changes
        both = old_changes | new_changes
        _set_environ({n: v for n, v in (environment | both).items() if v is not None})
        differing = sorted(
            name
            for name in both
            if old_changes.get(name, environment.get(name))
            != new_changes.get(name, environment.get(name))
        )
        start = dict(sys.modules)

        def late_imports() -> list[str]:
            new = modules.new_since(start)
            return sorted(n for n, found in new.items() if any(map(modules.holds, found)))

        # One file is loaded once, so there is nothing that could differ.
        yield Agents(agents[0], agents[1], late_imports, differing if isolate else [])
    finally:
        remember_keys()  # set during the runs, and an error may still be printed
        _set_environ(environment)
        _drop(modules.new_since(outer))
        sys.modules.update(outer)
        for package, child, submodule in hidden:
            setattr(package, child, submodule)
        sys.path[:] = outer_path


def _changes(start: Mapping[str, str], now: Mapping[str, str]) -> dict[str, str | None]:
    """The variables that are not as they were, None for a removed one."""
    return {n: now.get(n) for n in {*start, *now} if start.get(n) != now.get(n)}


def _set_environ(values: Mapping[str, str]) -> None:
    """In place: an agent may hold `os.environ` itself, by `from os import environ`."""
    for name in set(os.environ) - set(values):
        del os.environ[name]
    os.environ.update({n: v for n, v in values.items() if os.environ.get(n) != v})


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


def _file_of(module: Path | str, directory: Path) -> Path:
    """The file a reference names, found without importing anything."""
    if isinstance(module, Path):
        return module
    *packages, last = parts = module.split(".")
    for root in (directory, *map(Path, sys.path)):
        for file in (root.joinpath(*parts, "__init__.py"), root.joinpath(*packages, f"{last}.py")):
            if file.is_file():
                return Path(os.path.realpath(file))
    return directory.joinpath(*packages, f"{last}.py")  # it will not import, or has no file


def _checkouts(old: Path, new: Path) -> tuple[Path, ...]:
    """The two different files without their common ending, see the module's docstring."""
    a, b = old.parts, new.parts
    if old.name == new.name:
        ending = _same_start(a[::-1], b[::-1])
        return Path(*a[:-ending]), Path(*b[:-ending])
    start = _same_start(a, b) + 1
    return Path(*a[:start]), Path(*b[:start])


def _same_start(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    """How many parts are equal from the start."""
    pairs = enumerate(zip(a, b, strict=False))
    return next((i for i, (x, y) in pairs if x != y), min(len(a), len(b)))


class _Modules:
    """Tells which modules are the checkouts' or anyone's own, not installed ones."""

    def __init__(self, checkouts: tuple[Path, ...]) -> None:
        self._checkouts = checkouts
        self._seen: dict[str, Path | None] = {}  # resolving is slow
        prefixes = (sys.prefix, sys.base_prefix, sys.exec_prefix)
        stdlib = (sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib"))
        roots = [Path(os.path.realpath(root)) for root in (*prefixes, *stdlib)]
        # A prefix that holds a whole checkout says nothing about its files.
        self._installed = [
            root for root in roots if not any(c.is_relative_to(root) for c in checkouts)
        ]

    def _own(self, location: str) -> Path | None:
        """The resolved location, or None if it is installed, also in a .venv inside."""
        if location not in self._seen:
            path = Path(os.path.realpath(location))
            installed = {"site-packages", "dist-packages"} & set(path.parts) or any(
                path.is_relative_to(root) for root in self._installed
            )
            self._seen[location] = None if installed else path
        return self._seen[location]

    def holds(self, path: Path) -> bool:
        return any(path.is_relative_to(checkout) for checkout in self._checkouts)

    def inside(self, module: object) -> bool:
        return any(map(self.holds, self._paths(_locations(module))))

    def _paths(self, locations: list[str]) -> list[Path]:
        return [path for path in map(self._own, locations) if path is not None]

    def new_since(self, before: Mapping[str, object]) -> dict[str, list[Path]]:
        """The modules loaded since then that are not installed, and where they are."""
        found: dict[str, list[Path]] = {}
        for name, module in list(sys.modules.items()):
            if before.get(name, before) is module or _ours(name):
                continue
            locations = _locations(module)
            paths = self._paths(locations)
            # Without a location it is kept, unless it is an object that a module
            # put in its own place.
            replaced = "." not in name and not isinstance(module, ModuleType | None)
            if paths or (replaced and not locations):
                found[name] = paths
        return found


def _ours(name: str) -> bool:
    return name in ("__main__", "__mp_main__") or name.partition(".")[0] == "agenttrial"


def _locations(module: object) -> list[str]:
    try:
        file = getattr(module, "__file__", None)
        # A package without __init__.py only has a __path__.
        found = [file] if file else list(getattr(module, "__path__", []))
        return [location for location in found if isinstance(location, str)]
    except Exception:  # an odd module object
        return []


def _drop(names: Iterable[str]) -> list[tuple[ModuleType, str, object]]:
    """Forget these modules. Returns the attributes removed from packages that stay."""
    dropped = {name: sys.modules.pop(name) for name in names if not _ours(name)}
    removed: list[tuple[ModuleType, str, object]] = []
    for name, module in dropped.items():
        parent, _, child = name.rpartition(".")
        package = sys.modules.get(parent)
        # `from package import child` would still find it there. A dropped package
        # keeps its attributes: the agent that loaded it uses them.
        if package is not None and vars(package).get(child) is module:
            delattr(package, child)
            removed.append((package, child, module))
    return removed


def _refuse_shared(
    modules: _Modules, old: dict[str, list[Path]], new: dict[str, list[Path]]
) -> None:
    """Refuse if both agents loaded one file of a checkout, under any name."""
    before = {path for paths in old.values() for path in paths if path.is_file()}
    shared = {
        name: path
        for name, paths in new.items()
        for path in paths
        if path in before and modules.holds(path)
    }
    if not shared:
        return
    name, path = max(shared.items(), key=lambda item: item[0].count("."))
    more = f" and {len(shared) - 1} more" if len(shared) > 1 else ""
    raise CliError(
        f"old and new both loaded the module {name!r} from {path}{more}, so a version would "
        "be compared with itself. Check PYTHONPATH and what the agents add to sys.path."
    )


def _load(
    reference: str,
    module: Path | str,
    attr: str,
    directory: Path,
    file: Path,
    files: dict[Path, ModuleType],
) -> AgentRun:
    if isinstance(module, Path) and not module.is_file():
        raise CliError(f"{reference}: no such file: {module}")
    # For its sibling modules, like `python file.py` would.
    sys.path.insert(0, str(directory))
    importlib.invalidate_caches()
    try:
        # One file is run once, however it is named: `agent:bot` and `agent.py:bot2`.
        if file in files:
            loaded = files[file]
        elif isinstance(module, str):
            loaded = files[file] = importlib.import_module(module)
        else:
            loaded = files[file] = _import_file(module)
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
