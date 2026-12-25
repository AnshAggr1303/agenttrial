"""The deterministic checks of a test's `expect` (spec 005, rules 1 to 6).

No network and no logging: args and replies may hold private data.
"""

from __future__ import annotations

import reprlib
from typing import Any

from agenttrial.evals.models import CheckResult
from agenttrial.format import Conversation, ToolCall
from agenttrial.suite import Expect

_MAX_SHOWN = 200  # a value with a longer repr than this is cut
_WINDOW = 40  # characters shown of a long string; escapes can make each one 10 long
_MISSING = object()  # one side of a difference has no item here


def run_checks(expect: Expect | None, conversation: Conversation) -> list[CheckResult]:
    """One result for each rule present in `expect`, in the order of the spec."""
    if expect is None:
        return []
    path = conversation.tool_path
    checks: list[CheckResult] = []
    if expect.tools_in_order:
        checks.append(check_tools_in_order(expect.tools_in_order, path))
    if expect.tools_not_called:
        checks.append(check_tools_not_called(expect.tools_not_called, path))
    if expect.max_tool_calls is not None:  # 0 is a rule: no calls at all
        checks.append(check_max_tool_calls(expect.max_tool_calls, path))
    if expect.args:
        checks.append(check_args(expect.args, conversation))
    if expect.reply_contains:
        checks.append(check_reply_contains(expect.reply_contains, conversation))
    return checks


def check_tools_in_order(wanted: list[str], path: list[str]) -> CheckResult:
    calls = iter(path)
    for i, name in enumerate(wanted):
        if name not in calls:  # consumes `calls` up to the match
            return _result("tools_in_order", _out_of_order(wanted, i, path))
    return _result("tools_in_order")


def _out_of_order(wanted: list[str], i: int, path: list[str]) -> str:
    """Why `wanted[i]` found no call after the ones before it."""
    name = wanted[i]
    made = path.count(name)
    needed = wanted[: i + 1].count(name)
    if made >= needed:  # enough calls, so an earlier tool came too late for this one
        return f"{name} called too early, before {wanted[i - 1]}"
    if made:
        return f"not enough calls to {name}: needed {needed}, made {made}"
    later = wanted[i + 1] if i + 1 < len(wanted) else None
    return f"missing {name} before {later}" if later in path else f"missing {name}"


def check_tools_not_called(forbidden: list[str], path: list[str]) -> CheckResult:
    called = set(path)
    found = [name for name in dict.fromkeys(forbidden) if name in called]
    return _result("tools_not_called", f"called: {', '.join(found)}" if found else "")


def check_max_tool_calls(limit: int, path: list[str]) -> CheckResult:
    count = len(path)
    detail = f"{count} tool calls, at most {limit} allowed" if count > limit else ""
    return _result("max_tool_calls", detail)


def check_args(wanted: dict[str, dict[str, Any]], conversation: Conversation) -> CheckResult:
    calls: dict[str, list[ToolCall]] = {}
    for turn in conversation.turns:
        for call in turn.tool_calls:
            calls.setdefault(call.name, []).append(call)

    problems: list[str] = []
    for name, args in wanted.items():
        if name not in calls:
            problems.append(f"{name} was never called")
            continue
        # The closest call has the fewest differing keys; min keeps the first on a tie.
        closest, differing = min(
            ((call, _differing_keys(args, call.args)) for call in calls[name]),
            key=lambda pair: len(pair[1]),
        )
        if differing:
            shown = ", ".join(_difference(key, args[key], closest.args) for key in differing)
            problems.append(f"{name}: {shown}")
    return _result("args", "; ".join(problems))


def _differing_keys(wanted: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    return [k for k, value in wanted.items() if k not in actual or _differs(actual[k], value)]


def _differs(one: Any, other: Any) -> bool:
    try:
        return bool(one != other)
    except Exception:  # hand-built args only: one bad value must not stop all scoring
        return True


def _difference(key: str, expected: Any, actual: dict[str, Any]) -> str:
    if key not in actual:
        return f"{key} expected {_short(expected)}, but it is missing"
    try:
        return f"{key} {_compare(expected, actual[key])}"
    except Exception:  # hand-built args only, e.g. a dict that can't be read
        return f"{key} differs, but the values can't be shown"


def _compare(expected: Any, got: Any) -> str:
    """Both values, or for long ones the place where they first differ."""
    path: list[str] = []
    for _ in range(1000):  # a value may contain itself
        if _full(expected) is not None and _full(got) is not None:
            break
        step = _step(expected, got)
        if step is None:
            break
        label, expected, got = step
        path.append(label)
    where = "".join(path)
    if len(where) > 80:
        where = f"...{where[-80:]}"  # the end says most
    at = f"at {where}: " if where else ""

    left, right, note = _short(expected), _short(got), ""
    if _full(expected) is None or _full(got) is None:
        if isinstance(expected, int) and isinstance(got, int):
            expected, got, note = hex(expected), hex(got), " in hex"  # no digit limit
        if isinstance(expected, str) and isinstance(got, str):
            first = _common_prefix(expected, got)
            start = max(first - _WINDOW // 4, 0)
            left, right = _window(expected, start), _window(got, start)
            note += f" (first differ at character {first}; lengths {len(expected)} and {len(got)})"
    if left == right:  # e.g. NaN, or two objects with the same repr
        note += " (not equal, though they look the same)"
    return f"{at}expected {left}, got {right}{note}"


def _step(expected: Any, got: Any) -> tuple[str, Any, Any] | None:
    """The first item in which two dicts, or two lists, differ."""
    if isinstance(expected, dict) and isinstance(got, dict):
        for key in (*expected, *(k for k in got if k not in expected)):
            one, other = expected.get(key, _MISSING), got.get(key, _MISSING)
            if one is _MISSING or other is _MISSING or _differs(one, other):
                return f"[{_short(key)}]", one, other
    for kind in (list, tuple):
        if isinstance(expected, kind) and isinstance(got, kind):
            for i in range(max(len(expected), len(got))):
                one = expected[i] if i < len(expected) else _MISSING
                other = got[i] if i < len(got) else _MISSING
                if one is _MISSING or other is _MISSING or _differs(one, other):
                    return f"[{i}]", one, other
    return None


def _common_prefix(one: str, other: str) -> int:
    low, high = 0, min(len(one), len(other))
    while low < high:  # bisect: a loop over the characters of 1 MB is slow
        middle = (low + high + 1) // 2
        if one.startswith(other[low:middle], low):
            low = middle
        else:
            high = middle - 1
    return low


def _window(text: str, start: int) -> str:
    end = start + _WINDOW
    before = "..." if start else ""
    after = "..." if end < len(text) else ""
    return f"{before}{text[start:end]!r}{after}"


def check_reply_contains(wanted: list[str], conversation: Conversation) -> CheckResult:
    reply = next((t.text for t in reversed(conversation.turns) if t.role == "agent"), None)
    if reply is None:
        return _result("reply_contains", "there is no agent reply")
    folded = reply.casefold()
    missing = [_short(text) for text in wanted if text.casefold() not in folded]
    detail = f"missing from the reply: {', '.join(missing)}" if missing else ""
    return _result("reply_contains", detail)


def _result(name: str, problem: str = "") -> CheckResult:
    """A check passes when there is no problem to report."""
    return CheckResult(name=name, passed=not problem, detail=problem)


def _short(value: Any) -> str:
    """The whole value if it is of ordinary length, else its start."""
    if value is _MISSING:
        return "nothing"
    full = _full(value)
    if full is not None:
        return full
    try:
        if isinstance(value, str):
            return _window(value, 0)
        if isinstance(value, int):
            return f"{hex(value)[:_WINDOW]}..."
        return reprlib.repr(value)[:100]  # a few items of each level
    except Exception:
        return "<unprintable>"


def _full(value: Any) -> str | None:
    """repr(value) if it is of ordinary length, without building the repr of a huge one."""
    budget = _MAX_SHOWN
    todo = [value]
    try:
        while todo:
            item = todo.pop()
            if isinstance(item, str | bytes):
                budget -= len(item)
            elif isinstance(item, int):
                budget -= item.bit_length() // 4  # no more than its number of digits
            elif isinstance(item, dict | list | tuple | set | frozenset):
                budget -= len(item) + 1
                if budget >= 0:
                    todo.extend(item)
                    if isinstance(item, dict):
                        todo.extend(item.values())
            if budget < 0:
                return None
        text = repr(value)
    except Exception:  # e.g. a repr that raises
        return None
    return text if len(text) <= _MAX_SHOWN else None
