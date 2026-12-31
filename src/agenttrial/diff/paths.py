"""From a suite's runs to what changed in the tools called (spec 007). Pure: no I/O.

Rates and means are exact fractions, so that float noise can't decide what is notable.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction

from agenttrial.diff.models import PathDiff, PathOp, PathStat, ToolRate
from agenttrial.format import Conversation
from agenttrial.runner import RunResults

Path = tuple[str, ...]
# A notable line and its action. Built together: a tool name can contain anything,
# so the action can't be cut out of the line afterwards.
Note = tuple[str, str]


def diff_paths(results: RunResults, *, min_rate_change: float = 0.3) -> dict[str, PathDiff]:
    """Say for every test how the new version's tool calls differ from the old one's.

    A tool is notable when the share of runs that call it moved by at least
    `min_rate_change`. Raises ValueError unless that is a number from 0 to 1.
    """
    # The comparison is written so that NaN fails it.
    if (
        isinstance(min_rate_change, bool)
        or not isinstance(min_rate_change, (int, float))
        or not 0 <= min_rate_change <= 1
    ):
        raise ValueError("min_rate_change must be a number from 0 to 1")
    # The number the user typed, 3/10 for 0.3, not the float closest to it.
    threshold = Fraction(repr(float(min_rate_change)))
    return {
        test_id: _diff_test(test_id, runs.old, runs.new, threshold)
        for test_id, runs in results.tests.items()
    }


def _diff_test(
    test_id: str, old_runs: list[Conversation], new_runs: list[Conversation], threshold: Fraction
) -> PathDiff:
    old = [tuple(run.tool_path) for run in old_runs if not run.errored]
    new = [tuple(run.tool_path) for run in new_runs if not run.errored]
    top_old, top_new = _top(old), _top(new)
    ops: list[PathOp] = []
    tool_rates: list[ToolRate] = []
    notes: list[Note] = []
    empty = [name for name, paths in (("old", old), ("new", new)) if not paths]
    if empty:
        summary = f"no valid runs in {' or '.join(empty)}"
    else:
        assert top_old is not None and top_new is not None
        ops = _ops(top_old.path, top_new.path)
        rates = _rates(old, new)
        tool_rates = [
            ToolRate(tool=tool, old_rate=float(a), new_rate=float(b), change=float(b - a))
            for tool, a, b in rates
        ]
        notes = [
            *_rate_notes(rates, threshold),
            *_flip_notes(top_old.path, top_new.path),
            *_mean_notes(old, new),
        ]
        if notes:
            summary = notes[0][1]
        else:
            summary = "same path" if top_old.path == top_new.path else "top path changed"
    return PathDiff(
        test_id=test_id,
        top_old=top_old,
        top_new=top_new,
        ops=ops,
        tool_rates=tool_rates,
        notable=[line for line, _ in notes],
        summary=summary,
        old_valid=len(old),
        new_valid=len(new),
        old_errors=len(old_runs) - len(old),
        new_errors=len(new_runs) - len(new),
    )


def _top(paths: list[Path]) -> PathStat | None:
    if not paths:
        return None
    counts = Counter(paths)
    # Ties go to the shorter path, then by name, never to the run that came first.
    path = min(counts, key=lambda p: (-counts[p], len(p), p))
    return PathStat(path=list(path), share=counts[path] / len(paths), count=counts[path])


def _ops(old: list[str], new: list[str]) -> list[PathOp]:
    # autojunk would ignore a frequently called tool in a long path.
    matcher = SequenceMatcher(None, old, new, autojunk=False)
    return [
        PathOp(
            op=tag,
            tools=new[j1:j2] if tag == "insert" else old[i1:i2],
            new_tools=new[j1:j2] if tag == "replace" else None,
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
    ]


def _rates(old: list[Path], new: list[Path]) -> list[tuple[str, Fraction, Fraction]]:
    """Each tool's old and new rate, the largest change first."""
    # A set per run: a run that calls a tool twice counts once.
    old_calls, new_calls = (Counter(tool for p in paths for tool in set(p)) for paths in (old, new))
    rates = [
        (tool, Fraction(old_calls[tool], len(old)), Fraction(new_calls[tool], len(new)))
        for tool in old_calls.keys() | new_calls.keys()
    ]
    return sorted(rates, key=lambda rate: (-abs(rate[2] - rate[1]), rate[0]))


def _rate_notes(rates: list[tuple[str, Fraction, Fraction]], threshold: Fraction) -> list[Note]:
    notes: list[Note] = []
    for tool, old, new in rates:
        # An unchanged tool is never news, also at a threshold of 0.
        if old == new or abs(new - old) < threshold:
            continue
        if new < old:
            action = line = f"skipped {tool}"
        elif old == 0:
            action = line = f"new tool {tool}"
        else:
            action = line = f"calls {tool} more often"
        line += f" ({float(old):.0%} -> {float(new):.0%} of runs)"
        notes.append((line, action))
    return notes


def _flip_notes(old: list[str], new: list[str]) -> list[Note]:
    """Pairs of tools that the two most common paths call first in the opposite order."""
    old_at = {tool: i for i, tool in enumerate(dict.fromkeys(old))}
    shared = [tool for tool in dict.fromkeys(new) if tool in old_at]
    lines = [
        f"now calls {b} before {a}"
        for i, b in enumerate(shared)
        for a in shared[i + 1 :]
        if old_at[a] < old_at[b]
    ]
    return [(line, line) for line in lines]


def _mean_notes(old: list[Path], new: list[Path]) -> list[Note]:
    old_mean, new_mean = (Fraction(sum(map(len, paths)), len(paths)) for paths in (old, new))
    if abs(new_mean - old_mean) < 1:
        return []
    line = f"average tool calls {float(old_mean):.1f} -> {float(new_mean):.1f}"
    return [(line, line)]
