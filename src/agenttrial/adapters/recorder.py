"""Collects what happens during one agent run: tool calls and token usage.

This code runs inside the developer's agent, so it must never break it (spec 002,
rule 7), and it must never log values or messages, which may hold secrets (rule 9).
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from numbers import Real
from typing import Any

from pydantic import BaseModel, ConfigDict

from agenttrial.format import TokenUsage, ToolCall

_log = logging.getLogger("agenttrial")

# Pydantic refuses to write or read very deep JSON. Stay well below its limit,
# because a value sits several levels down inside a Conversation.
_MAX_DEPTH = 100

_SURROGATES = re.compile("[\ud800-\udfff]")


def clean_text(text: str) -> str:
    """Replace lone surrogates, which pydantic str fields and JSON output reject."""
    return _SURROGATES.sub("\ufffd", text)


def describe_error(exc: BaseException) -> str:
    """'<Type>: <message>', even if the exception can't print itself."""
    try:
        message = str(exc)
    except Exception:
        message = "<unreadable message>"
    return clean_text(f"{type(exc).__name__}: {message}")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # {1: "a", "1": "b"} would otherwise silently lose a value.
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("keys collide as JSON")
    return data


def _check_depth(value: Any, levels: int = _MAX_DEPTH) -> None:
    if not isinstance(value, dict | list):
        return
    if levels == 0:
        raise ValueError("nested too deeply")
    for item in value.values() if isinstance(value, dict) else value:
        _check_depth(item, levels - 1)


def _snapshot(value: Any) -> Any:
    """A detached, plain JSON copy of `value`, or its repr if there is none."""
    try:
        # NaN and infinity are refused because pydantic would write them as null.
        text = json.dumps(value, allow_nan=False, ensure_ascii=False)
        data = json.loads(clean_text(text), object_pairs_hook=_unique_keys)
        _check_depth(data)
        return data
    except Exception:
        pass
    try:
        return clean_text(repr(value))
    except Exception as exc:
        _log.warning(
            "could not record a %s value: repr raised %s",
            type(value).__name__,
            type(exc).__name__,
        )
        return f"<unrepresentable {type(value).__name__}>"


class Call:
    """One tool call in progress. Finish or fail it when the tool is done."""

    def __init__(self, name: str, args: dict[str, Any]) -> None:
        self._name = name
        self._args = args
        # (result, error, latency_ms), replaced in one step so that a reader in
        # another thread never sees half of an outcome.
        self._outcome: tuple[Any, str | None, int | None] = (None, None, None)
        self._started = time.perf_counter()

    def finish(self, result: Any) -> None:
        # Time first: copying a big result is not the tool's latency.
        latency_ms = self._elapsed_ms()
        self._outcome = (_snapshot(result), None, latency_ms)

    def fail(self, exc: BaseException) -> None:
        latency_ms = self._elapsed_ms()
        self._outcome = (None, describe_error(exc), latency_ms)

    def _elapsed_ms(self) -> int:
        return round((time.perf_counter() - self._started) * 1000)

    def _to_tool_call(self) -> ToolCall:
        result, error, latency_ms = self._outcome
        return ToolCall(
            name=self._name, args=self._args, result=result, error=error, latency_ms=latency_ms
        )


def _token_count(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("tokens must be a non-negative int")
    return int(value)


def _cost(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, Real | Decimal) or isinstance(value, bool):
        raise ValueError("cost must be a number")
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("cost must be finite and non-negative")
    return cost


class RunInfo(BaseModel):
    """Which run the code is in, as given to `.run` or by `run_suite`. Read-only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    test_id: str | None = None
    run_index: int | None = None


class Recorder:
    """Everything recorded during one run.

    Tools may run in several threads at once. We only ever append to lists and
    sum on reading, so no lock is needed and nothing gets lost.
    """

    def __init__(self, run: RunInfo | None = None) -> None:
        self.run = run or RunInfo()
        self._calls: list[Call] = []
        self._usage: list[tuple[int | None, int | None, float | None, bool]] = []

    def start_call(self, name: str, args: Mapping[str, Any]) -> Call:
        """Record a call before the tool runs, so the list is in start order."""
        try:
            name = clean_text(name) or "<unnamed>"
        except Exception as exc:
            _log.warning("could not record a tool name: %s", type(exc).__name__)
            name = "<unnamed>"
        snapshot: dict[str, Any] = {}
        try:
            for key, value in args.items():
                snapshot[clean_text(key)] = _snapshot(value)
        except Exception as exc:
            _log.warning("could not record tool arguments: %s", type(exc).__name__)
        call = Call(name, snapshot)
        self._calls.append(call)
        # Replay seam: every recorded tool passes here before it runs, so a stored
        # result could later be handed back from here instead of running the tool.
        return call

    def add_usage(
        self,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
        simulated: bool = False,
    ) -> None:
        """Store one usage report. An invalid value drops the whole report."""
        try:
            if not isinstance(simulated, bool):
                raise TypeError("simulated must be a bool")
            report = (
                _token_count(input_tokens),
                _token_count(output_tokens),
                _cost(cost_usd),
                simulated,
            )
        except Exception as exc:
            _log.warning("ignored an invalid usage report: %s", type(exc).__name__)
            return
        self._usage.append(report)

    def tool_calls(self) -> list[ToolCall]:
        """New objects each time, so later activity can't change what was returned."""
        return [call._to_tool_call() for call in list(self._calls)]

    def tokens(self) -> TokenUsage | None:
        """Summed tokens, or None if the agent reported none."""
        usage = list(self._usage)
        inputs = [report[0] for report in usage if report[0] is not None]
        outputs = [report[1] for report in usage if report[1] is not None]
        if not inputs and not outputs:
            return None
        return TokenUsage(input=sum(inputs), output=sum(outputs))

    def cost_usd(self) -> float | None:
        """Summed cost, or None if the agent reported none."""
        costs = [report[2] for report in list(self._usage) if report[2] is not None]
        if not costs:
            return None
        total = sum(costs)
        # Huge costs can add up to infinity, which JSON can't hold.
        return total if math.isfinite(total) else None

    def cost_simulated(self) -> bool:
        """True if any report that carried a cost was simulated."""
        return any(report[2] is not None and report[3] for report in list(self._usage))


_current: ContextVar[Recorder | None] = ContextVar("agenttrial_recorder", default=None)


def current() -> Recorder | None:
    """The recorder of the run we are in, or None outside a run."""
    return _current.get()


@contextmanager
def recording(run: RunInfo | None = None) -> Iterator[Recorder]:
    """Record into a new Recorder, then restore the previous one (runs can nest)."""
    recorder = Recorder(run)
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)
