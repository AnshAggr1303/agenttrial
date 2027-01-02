"""The helper code that the agents of the process tests run has to be right itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from process_helpers import HEAD


def test_seen_ignores_a_line_that_is_still_being_written(tmp_path: Path):
    log = tmp_path / "events.log"
    agent: dict[str, Any] = {"__file__": str(tmp_path / "agents.py")}
    exec(HEAD.format(log=str(log)), agent)
    note, seen = agent["note"], agent["seen"]

    note("start", "old")
    note("end", "old")
    whole = log.read_text()
    note("end", "old")
    last = log.read_text().removeprefix(whole)
    assert last.endswith("}\n")

    for cut in range(len(last)):  # everywhere, up to a line that only lacks its newline
        log.write_text(whole + last[:cut])
        assert (seen("start", "old"), seen("end", "old")) == (1, 1), last[:cut]

    log.write_text(whole + last)
    assert (seen("start", "old"), seen("end", "old")) == (1, 2)
    assert seen("end", "new") == 0
