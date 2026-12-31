"""Where each version starts, and whether two checkouts share files (ADR-0003)."""

from __future__ import annotations

import os
import sys
import sysconfig
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import agenttrial
from agenttrial.cli.agents import Reference
from agenttrial.cli.text import CliError

_MARKERS = (".git", "pyproject.toml")
_INSTALLED = ("site-packages", "dist-packages")
Modules = Sequence[tuple[str, str, bool]]  # name, file, whether the agent brought it in


class Layout(NamedTuple):
    directories: tuple[Path, Path]  # where old and new start
    roots: tuple[Path, Path] | None  # two checkouts to keep apart, or None


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a == b


def project_root(folder: Path) -> Path | None:
    for candidate in (folder, *folder.parents):
        if any((candidate / marker).exists() for marker in _MARKERS):
            return candidate
    return None


def layout(
    references: tuple[Reference, Reference], given: tuple[Path | None, Path | None], here: Path
) -> Layout:
    """`given` are --old-dir and --new-dir, which win."""
    folders = [Path(r.file).parent if r.file else Path(r.directory) for r in references]
    roots = [project_root(folder) for folder in folders]
    # A module that can't be looked up is in no folder: loading it will say what is wrong.
    apart = all(r.file for r in references) and not _same(*folders)
    if apart and None in roots:
        if None in given:
            raise CliError(
                f"{folders[0]} and {folders[1]}: without a .git or pyproject.toml above both "
                "agents, we can't tell where each version should start. Give both --old-dir "
                "and --new-dir."
            )
        roots = [root or directory for root, directory in zip(roots, given, strict=True)]
    old, new = roots
    two = None if old is None or new is None or _same(old, new) else (old, new)
    old_dir, new_dir = (
        directory or (two[side] if two else here) for side, directory in enumerate(given)
    )
    return Layout((old_dir, new_dir), two)


def _under(file: str, folders: tuple[str, ...]) -> bool:
    return file.startswith(tuple(f"{folder}{os.sep}" for folder in folders))


def _ignored_folders() -> tuple[str, ...]:
    """The standard library and AgentTrial, which both versions use."""
    paths = sysconfig.get_paths()
    ours = os.path.dirname(agenttrial.__file__)
    folders = (paths["stdlib"], paths["platstdlib"], os.path.join(sys.base_prefix, "DLLs"), ours)
    return tuple(os.path.realpath(folder) for folder in folders)


def _installed(file: str) -> bool:
    return any(part in _INSTALLED for part in Path(file).parts)


def _copy_in(root: Path, name: str) -> Path | None:
    """A module or package of this name in the checkout."""
    for base in (root, root / "src"):
        if (base / f"{name}.py").is_file():
            return base / f"{name}.py"
        # A folder of settings or data is no module.
        if (base / name).is_dir() and next((base / name).rglob("*.py"), None):
            return base / name
    return None


def _key(path: Path) -> tuple[int, int] | str:
    """One directory, however it is spelled: links, or upper and lower case."""
    try:
        status = path.stat()
    except OSError:
        return str(path)
    return status.st_dev, status.st_ino


def shared_files(roots: tuple[Path, Path], modules: tuple[Modules, Modules]) -> str | None:
    """Why the two versions were not kept apart, or None."""
    sides = ("old", "new")
    owners = {_key(root): side for side, root in zip(sides, roots, strict=True)}
    ignored = _ignored_folders()
    loaded: list[dict[tuple[object, str], str]] = [{}, {}]
    for index, side in enumerate(sides):
        looked_up: set[str] = set()  # one look per package, not per submodule
        for name, file, added in modules[index]:
            if _installed(file):
                top = name.partition(".")[0]
                if not added or top in looked_up:
                    continue
                looked_up.add(top)
                for root in roots:
                    if copy := _copy_in(root, top):
                        return (
                            f"the {side} version imported the installed {top} ({file}), but "
                            f"there is also {copy}, which is not used"
                        )
                continue
            if _under(file, ignored):
                continue
            path = Path(file)
            # The innermost root that holds it: one checkout may be inside the other.
            owner = next((owners[k] for p in path.parents if (k := _key(p)) in owners), side)
            if owner != side:
                return f"the {side} version loaded {file}, a file of the {owner} checkout"
            loaded[index][_key(path.parent), path.name] = file
    for key, file in loaded[0].items():
        if key in loaded[1]:
            return f"both versions loaded {file}, so they were not kept apart"
    return None
