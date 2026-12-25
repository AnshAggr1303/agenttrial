"""The deterministic checks of a test's `expect` (spec 005, rules 1 to 6).

No network and no logging: args and replies may hold private data.
"""

from __future__ import annotations

import reprlib
from typing import Any

from agenttrial.evals.models import CheckResult
from agenttrial.format import Conversation, ToolCall
from agenttrial.suite import Expect

_MAX_SHOWN = 80  # characters of one value in a detail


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
    return [key for key, value in wanted.items() if key not in actual or actual[key] != value]


def _difference(key: str, expected: Any, actual: dict[str, Any]) -> str:
    got = f"got {_short(actual[key])}" if key in actual else "but it is missing"
    return f"{key} expected {_short(expected)}, {got}"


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
    try:
        text = reprlib.repr(value)  # doesn't build the whole text of a huge value
    except Exception:  # e.g. an int with too many digits to print
        return "<unprintable>"
    return text if len(text) <= _MAX_SHOWN else f"{text[: _MAX_SHOWN - 3]}..."
