"""The decorators a developer puts on their agent and its tools (spec 002).

The log rules of the recorder apply here too: only exception type names are
logged, never values or messages.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import logging
import time
import uuid
from collections.abc import Callable, Coroutine
from types import CoroutineType
from typing import Any, Generic, ParamSpec, TypeVar, cast, overload

from agenttrial.adapters.recorder import Call, clean_text, current, describe_error, recording
from agenttrial.format import Conversation, Outcome, Turn

_log = logging.getLogger("agenttrial")

P = ParamSpec("P")
R = TypeVar("R")


def _add_keywords(described: dict[str, Any], keywords: dict[str, Any]) -> None:
    # f(name, /, **kw) takes f("a", name="b"): the keyword is kept as "**name".
    for key, value in keywords.items():
        while key in described:
            key = f"**{key}"
        described[key] = value


def _describe_args(
    func: Callable[..., object], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The arguments that were passed, by parameter name. Never raises."""
    try:
        signature = inspect.signature(func)
        parameters = signature.parameters
        described: dict[str, Any] = {}
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            # Wrong arguments: the function raises on its own. Keep what has a name.
            positional = [p.name for p in parameters.values() if p.kind <= p.POSITIONAL_OR_KEYWORD]
            described.update(zip(positional, args, strict=False))
            _add_keywords(described, kwargs)
        else:
            for name, value in bound.arguments.items():
                kind = parameters[name].kind
                if kind == inspect.Parameter.VAR_POSITIONAL:
                    if value:
                        described[name] = list(value)
                elif kind == inspect.Parameter.VAR_KEYWORD:
                    _add_keywords(described, value)
                else:
                    described[name] = value
        # An object's repr is noise at best, and may show the secrets it holds.
        first = next(iter(parameters), None)
        if first in ("self", "cls"):
            described.pop(first, None)
        return described
    except Exception as exc:
        _log.warning("could not describe tool arguments: %s", type(exc).__name__)
        return {}


def _start_call(
    func: Callable[..., object], name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Call | None:
    recorder = current()
    if recorder is None:
        return None
    return recorder.start_call(name, _describe_args(func, args, kwargs))


def _is_coroutine(value: object) -> bool:
    # inspect.iscoroutine without its look at __class__, which may be a property that
    # raises. Tasks and futures don't count: the agent must get those back as they are.
    return type(value) is CoroutineType


async def _finish_later(call: Call, pending: Coroutine[Any, Any, Any]) -> Any:
    """Await what a tool returned, and only then record how the call ended."""
    try:
        result = await pending
    except BaseException as exc:
        call.fail(exc)
        raise
    call.finish(result)
    return result


def _record_tool(func: Callable[P, R], name: str | None) -> Callable[P, R]:
    # A new variable, so that the wrappers below see it as a str.
    recorded: str = name if name is not None else getattr(func, "__name__", type(func).__name__)

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            call = _start_call(func, recorded, args, kwargs)
            if call is None:
                return await func(*args, **kwargs)
            try:
                result = await func(*args, **kwargs)
            except BaseException as exc:  # a cancelled tool must show up too
                call.fail(exc)
                raise
            call.finish(result)
            return result

        return cast("Callable[P, R]", async_wrapper)

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        call = _start_call(func, recorded, args, kwargs)
        if call is None:
            return func(*args, **kwargs)
        try:
            result = func(*args, **kwargs)
        except BaseException as exc:
            call.fail(exc)
            raise
        # E.g. an async function behind a sync decorator: it has not run yet.
        if _is_coroutine(result):
            return cast("R", _finish_later(call, cast("Coroutine[Any, Any, Any]", result)))
        call.finish(result)
        return result

    return wrapper


@overload
def tool(func: Callable[P, R], /) -> Callable[P, R]: ...
@overload
def tool(*, name: str | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]: ...
def tool(func: Callable[..., Any] | None = None, /, *, name: str | None = None) -> Any:
    """Record every call of a sync or async function made during an agent run.

    Use as `@tool` or `@tool(name="...")`. `name` only changes the recorded name.
    """
    if name == "":
        raise ValueError("a tool name must not be empty")
    if func is None:
        return functools.partial(_record_tool, name=name)
    return _record_tool(func, name)


def _input_turns(messages: list[dict[str, Any]]) -> list[Turn]:
    turns: list[Turn] = []
    for index, message in enumerate(messages):
        # The errors name the position only: the message itself may hold secrets.
        try:
            role, text = message["role"], message["text"]
        except (KeyError, TypeError):
            raise ValueError(f"message {index} needs a 'role' and a 'text'") from None
        if role not in ("user", "agent", "system"):
            raise ValueError(f"message {index}: role must be 'user', 'agent' or 'system'")
        if not isinstance(text, str):
            raise ValueError(f"message {index}: text must be a str")
        turns.append(Turn(role=role, text=clean_text(text)))
    return turns


class AgentRun(Generic[P, R]):
    """An agent function that can also be run and recorded. Made by `agent`."""

    def __init__(self, func: Callable[P, R], version: str) -> None:
        # updated=() so that attributes of the function can't hide `run` or `version`.
        functools.update_wrapper(self, func, updated=())
        self._func = func
        self.version = version

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the agent function as if it were not decorated."""
        return self._func(*args, **kwargs)

    async def run(
        self,
        messages: list[dict[str, Any]],
        *,
        test_id: str | None = None,
        run_index: int | None = None,
    ) -> Conversation:
        """Call the agent once and return what happened.

        A crash of the agent is part of the result, not an exception. Invalid
        input raises ValueError before the agent is called.
        """
        # Everything the Conversation could reject is checked first, so that a
        # bad input never costs a model call.
        turns = _input_turns(messages)
        if test_id is not None:
            if not isinstance(test_id, str):
                raise ValueError("test_id must be a str")
            test_id = clean_text(test_id)
        if run_index is not None and (
            not isinstance(run_index, int) or isinstance(run_index, bool) or run_index < 0
        ):
            raise ValueError("run_index must be a non-negative int")
        # The agent may change its messages; the caller's must stay as they were.
        messages = copy.deepcopy(messages)

        with recording() as recorder:
            reply, failure, seconds = await self._attempt(messages)

        text, error = "", None
        if failure is not None:
            error = describe_error(failure)
        # Not isinstance, which would run a __class__ property of the reply.
        elif issubclass(type(reply), str):
            text = clean_text(cast("str", reply))
        else:
            kind = type(reply).__name__
            error = describe_error(TypeError(f"the agent must return a str, not {kind}"))

        turns.append(
            Turn(
                role="agent",
                text=text,
                tool_calls=recorder.tool_calls(),
                latency_ms=round(seconds * 1000),
                tokens=recorder.tokens(),
            )
        )
        return Conversation(
            id=uuid.uuid4().hex,
            agent_version=clean_text(self.version),
            test_id=test_id,
            run_index=run_index,
            turns=turns,
            outcome=Outcome(ended_by="agent" if error is None else "error", error=error),
            cost_usd=recorder.cost_usd(),
        )

    async def _attempt(
        self, messages: list[dict[str, Any]]
    ) -> tuple[object, BaseException | None, float]:
        """Return the reply or what the agent raised, and the seconds the agent took."""
        func = cast("Callable[[list[dict[str, Any]]], Any]", self._func)
        task = cast("asyncio.Task[Any]", asyncio.current_task())
        # Not zero if the surrounding task has handled a cancellation before.
        cancellations = task.cancelling()
        seconds = 0.0

        def call() -> tuple[object, BaseException | None, float]:
            # Timed here, so that waiting for a free thread doesn't count. Caught
            # here, because a future can't carry StopIteration.
            started = time.perf_counter()
            try:
                reply, failure = func(messages), None
            except (Exception, asyncio.CancelledError) as exc:
                reply, failure = None, exc
            return reply, failure, time.perf_counter() - started

        try:
            if inspect.iscoroutinefunction(func):
                reply = func(messages)
            else:
                # A thread keeps the event loop free, and to_thread copies the
                # context, so tools still find this run's recorder.
                reply, failure, seconds = await asyncio.to_thread(call)
                if failure is not None:
                    return None, failure, seconds
            # Awaited here: on the caller's loop and inside the recording context.
            if _is_coroutine(reply):
                started = time.perf_counter()
                try:
                    reply = await cast("Coroutine[Any, Any, object]", reply)
                finally:
                    seconds += time.perf_counter() - started
        except (Exception, asyncio.CancelledError) as exc:
            # A new cancellation request means the caller wants the run to stop.
            # Otherwise the CancelledError is the agent's own, so it is a crash.
            if isinstance(exc, asyncio.CancelledError) and task.cancelling() > cancellations:
                raise
            return None, exc, seconds
        return reply, None, seconds


def agent(*, version: str) -> Callable[[Callable[P, R]], AgentRun[P, R]]:
    """Mark a sync or async `messages -> reply` function as an agent.

    `version` tells the old and the new agent apart, so it must not be empty.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version:
        raise ValueError("version must not be empty")

    def decorate(func: Callable[P, R]) -> AgentRun[P, R]:
        return AgentRun(func, version)

    return decorate


def record_usage(
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
) -> None:
    """Add tokens and cost to the current run. Does nothing outside a run."""
    recorder = current()
    if recorder is not None:
        recorder.add_usage(
            input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost_usd
        )
