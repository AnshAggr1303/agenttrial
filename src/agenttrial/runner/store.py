"""Save a suite run to disk and read it back exactly (spec 004, rule 11).

<runs_dir>/<run_id>/<version>/<test_id>/<run_index>.json, one per Conversation,
and <runs_dir>/<run_id>/results.json, which only says which of them there are.
No path is stored: names are worked out again on loading, so an edited
results.json can't point outside the run directory.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import string
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from agenttrial.format import Conversation
from agenttrial.runner.models import RunResults, StoppedReason, TestRuns

_RESULTS = "results.json"
_RANDOM = string.ascii_lowercase + string.digits

# Only ASCII is used as it is: how file systems treat other characters differs
# (case, Unicode normal form), and so do Python's Unicode tables between versions.
# Left out: control characters and what Windows forbids, <>:"/\|?*
_PLAIN = re.compile(r"(?!\.)[ !#-)+-.0-9;=@-\[\]-{}~]{1,100}(?<![. ])")
# Windows reserves these, also with an extension ("nul.txt").
_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", "clock$"} | {
    f"{port}{number}" for port in ("com", "lpt") for number in range(10)
}

_T = TypeVar("_T")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _TestSummary(_Model):
    old: list[int]  # run indexes, in the order of the results
    new: list[int]

    @field_validator("old", "new")
    @classmethod
    def _ascending(cls, indexes: list[int]) -> list[int]:
        # A repeat would load one run twice and skew the statistics, and results
        # are ordered by run number. Gaps are fine: a cancelled suite leaves them.
        if any(a >= b for a, b in pairwise(indexes)):
            raise ValueError("a run number is repeated or out of order")
        return indexes


class _Summary(_Model):
    """The content of results.json."""

    run_id: str
    started_at: AwareDatetime
    finished_at: AwareDatetime
    old_version: str
    new_version: str
    total_cost_usd: float = Field(ge=0)
    stopped_reason: StoppedReason | None
    tests: dict[str, _TestSummary]


def _is_plain(name: str) -> bool:
    if not _PLAIN.fullmatch(name):
        return False
    lower = name.lower()
    return lower != _RESULTS and lower.split(".")[0].rstrip(" ") not in _DEVICES


def _hashed(name: str, attempt: int) -> str:
    """A safe name that still shows what it stands for."""
    readable = re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:40]
    data = f"{attempt}:{name}".encode("utf-8", "surrogatepass")
    return f"{readable}-{hashlib.sha256(data).hexdigest()[:12]}"


def _file_names(originals: Iterable[str]) -> dict[str, str]:
    """A file name for each original, unique among them even when case is ignored.

    Depends only on which originals there are, not on their order.
    """
    names = {name: name if _is_plain(name) else _hashed(name, 0) for name in originals}
    attempt = 0
    while True:
        counts = Counter(name.lower() for name in names.values())
        clashing = [key for key, name in names.items() if counts[name.lower()] > 1]
        if not clashing:
            return names
        attempt += 1
        for key in clashing:
            names[key] = _hashed(key, attempt)


def _conversation_path(run_dir: Path, version: str, test: str, run_index: int) -> Path:
    return run_dir / version / test / f"{run_index}.json"


class RunStore:
    """The directory of one suite run."""

    def __init__(
        self,
        runs_dir: str | Path,
        *,
        started_at: datetime,
        old_version: str,
        new_version: str,
        test_ids: Sequence[str],
    ) -> None:
        """Create a new run directory. Raises OSError if that isn't possible."""
        self._versions = _file_names([old_version, new_version])
        self._tests = _file_names(test_ids)
        # Absolute, so an agent that changes the working directory can't move the store.
        root = Path(runs_dir).absolute()
        root.mkdir(parents=True, exist_ok=True)
        stamp = started_at.astimezone(UTC).strftime("%Y%m%d-%H%M%S")
        while True:
            self.run_id = f"{stamp}-{''.join(secrets.choice(_RANDOM) for _ in range(4))}"
            self.path = root / self.run_id
            try:
                self.path.mkdir()
                return
            except FileExistsError:
                continue  # another run's directory is never reused

    def save_conversation(self, conversation: Conversation) -> None:
        """Write one run. Its version, test id and run index say where."""
        version = self._versions.get(conversation.agent_version)
        test = self._tests.get(conversation.test_id or "")
        if version is None or test is None or conversation.run_index is None:
            raise ValueError("the conversation is not a run of this suite")
        path = _conversation_path(self.path, version, test, conversation.run_index)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(conversation.to_json(), encoding="utf-8")

    def save_results(self, results: RunResults) -> None:
        """Write results.json: all of it, or nothing."""
        # Loading works the file names out from these, so they must be the same.
        versions = {results.old_version, results.new_version}
        if versions != set(self._versions) or set(results.tests) != set(self._tests):
            raise ValueError("the results are not those of this run's versions and tests")
        summary = _Summary.model_validate(
            {
                **results.model_dump(exclude={"tests"}),
                "tests": {
                    test_id: {
                        "old": [conversation.run_index for conversation in runs.old],
                        "new": [conversation.run_index for conversation in runs.new],
                    }
                    for test_id, runs in results.tests.items()
                },
            }
        )
        # The leading dot keeps it apart from every version's directory.
        temporary = self.path / f".{_RESULTS}.tmp"
        temporary.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        os.replace(temporary, self.path / _RESULTS)


def _read(path: Path, parse: Callable[[bytes], _T], label: str) -> _T:
    """Read and validate a file, or raise a ValueError that names it."""
    try:
        return parse(path.read_bytes())
    except OSError as exc:
        reason = f"cannot read file: {exc.strerror or type(exc).__name__}"
    except ValueError:
        # pydantic's message quotes the file, which may hold secrets.
        reason = "damaged or not the expected content"
    # Raised out here so that the pydantic error isn't kept as its context.
    raise ValueError(f"{label}{str(path)!r}: {reason}")


def load_results(path: str | Path) -> RunResults:
    """Read the run directory `path`. A missing or damaged file raises ValueError."""
    run_dir = Path(path)
    summary = _read(run_dir / _RESULTS, _Summary.model_validate_json, "")
    versions = _file_names([summary.old_version, summary.new_version])
    test_names = _file_names(summary.tests)

    def load(version: str, test_id: str, run_index: int) -> Conversation:
        file = _conversation_path(run_dir, versions[version], test_names[test_id], run_index)
        label = f"version {version!r}, test {test_id!r}: "
        conversation = _read(file, Conversation.from_json, label)
        found = (conversation.agent_version, conversation.test_id, conversation.run_index)
        if found != (version, test_id, run_index):
            raise ValueError(f"{label}{str(file)!r}: holds a different run")
        return conversation

    tests = {
        test_id: TestRuns(
            test_id=test_id,
            old=[load(summary.old_version, test_id, index) for index in runs.old],
            new=[load(summary.new_version, test_id, index) for index in runs.new],
        )
        for test_id, runs in summary.tests.items()
    }
    return RunResults(tests=tests, **summary.model_dump(exclude={"tests"}))
