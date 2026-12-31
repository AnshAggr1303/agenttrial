"""The rule for where each version starts, and the check for shared files."""

from pathlib import Path

import pytest

from agenttrial.cli.agents import Reference
from agenttrial.cli.checkouts import layout, project_root, shared_files
from agenttrial.cli.text import CliError


def at(folder: Path, name: str, *, found: bool = True) -> Reference:
    file = str(folder / name) if found else None
    return Reference(name, str(folder / name), "bot", str(folder), file)


def make(root: Path, *files: str) -> None:
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()


def test_nearest_root(tmp_path: Path):
    make(tmp_path, ".git/HEAD", "services/a/pyproject.toml", "services/a/src/x.py")
    assert project_root(tmp_path / "services/a/src") == tmp_path / "services/a"
    assert project_root(tmp_path / "services") == tmp_path


def test_where_the_versions_start(tmp_path: Path):
    make(tmp_path, "old/.git", "new/.git", "old/a.py", "new/a.py", "plain/x.py", "other/x.py")
    here = tmp_path / "here"
    two = at(tmp_path / "old", "a.py"), at(tmp_path / "new", "a.py")
    assert layout(two, (None, None), here) == (
        (tmp_path / "old", tmp_path / "new"),
        (tmp_path / "old", tmp_path / "new"),
    )
    assert layout(two, (here, None), here).directories == (here, tmp_path / "new")
    plain = at(tmp_path / "plain", "x.py"), at(tmp_path / "other", "x.py")
    for given in ((None, None), (here, None), (None, here)):
        with pytest.raises(CliError, match="--old-dir"):
            layout(plain, given, here)
    assert layout(plain, (here, tmp_path), here) == ((here, tmp_path), (here, tmp_path))
    together = at(tmp_path / "plain", "x.py"), at(tmp_path / "plain", "y.py")
    assert layout(together, (None, None), here) == ((here, here), None)
    # A module that can't be found is left to the import, which says what is wrong.
    unknown = at(tmp_path / "plain", "x.py"), at(tmp_path / "other", "x", found=False)
    assert layout(unknown, (None, None), here) == ((here, here), None)


def test_files_that_both_would_share(tmp_path: Path):
    make(tmp_path, "old/a.py", "new/a.py", "old/inner/a.py", "third/b.py")
    old, new = roots = tmp_path / "old", tmp_path / "new"

    def check(one: Path, two: Path, between: tuple[Path, Path] = roots) -> str | None:
        return shared_files(between, ([("a", str(one), True)], [("a", str(two), True)]))

    assert check(old / "a.py", new / "a.py") is None
    assert "a file of the new checkout" in (check(new / "a.py", new / "a.py") or "")
    assert "both versions" in (check(tmp_path / "third/b.py", tmp_path / "third/b.py") or "")
    nested = (old / "inner", old)  # one checkout inside the other: the innermost root counts
    assert check(old / "inner/a.py", old / "a.py", nested) is None
    assert check(old / "a.py", old / "a.py", nested) is not None


def test_installed_module_that_a_checkout_has_too(tmp_path: Path):
    installed = str(tmp_path / "site-packages/atx/__init__.py")
    old, new = roots = tmp_path / "old", tmp_path / "new"
    make(tmp_path, "old/a.py", "new/atx/settings.yaml")

    def check(added: bool) -> str | None:
        return shared_files(roots, ([("atx", installed, added)], [("atx", installed, added)]))

    assert check(True) is None  # a folder without Python files is no module
    make(new, "src/atx/deep/code.py")
    assert str(new / "src" / "atx") in (check(True) or "")
    assert check(False) is None  # AgentTrial had it already
    assert old != new
