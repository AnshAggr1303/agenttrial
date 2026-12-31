"""The decorators a developer puts on their agent and its tools (spec 002).

The log rules of the recorder apply here too: only exception type names are
logged, never values or messages.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import functools
import inspect
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Coroutine
from concurrent.futures import Executor
from types import CoroutineType
from typing import Any, Generic, ParamSpec, TypeVar, cast, overload

from agenttrial.adapters.recorder import (
    Call,
    RunInfo,
    clean_text,
    current,
    describe_error,
    recording,
)
from agenttrial.format import Conversation, Outcome, Turn

_log = logging.getLogger("agenttrial")

P = ParamSpec("P")
R = TypeVar("R")

# The reply, what the agent raised, and the seconds the agent took.
_Attempt = tuple[object, BaseException | None, float]

_NOT_STARTED = (
    "the agent was not started: the thread pool is shut down, broken or can't start a thread"
)


class AgentRunError(RuntimeError):
    """`.run` could not start the agent, so there is no run to report."""


# The event loop only holds weak references to tasks. An agent we stopped waiting
# for is kept here, so that it isn't garbage-collected while it is still running.
_abandoned: set[asyncio.Task[None]] = set()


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


def _mark(began: asyncio.Future[float], started: float) -> None:
    """Tell whoever times the agent when it began."""
    if not began.done():
        began.set_result(started)


async def _call_in_thread(
    func: Callable[[list[dict[str, Any]]], Any],
    messages: Any,
    executor: Executor | None,
    began: asyncio.Future[float],
) -> _Attempt:
    """Call a sync function on a worker thread, which keeps the event loop free."""
    loop = asyncio.get_running_loop()
    handed_over = threading.Event()
    accepted = begun = abandoned = False
    lock = threading.Lock()
    unawaited: list[Coroutine[Any, Any, Any]] = []

    def call() -> _Attempt:
        # A pool queues work before it starts a thread, and may fail in between.
        # Another worker could then run an agent we reported as not started.
        nonlocal begun
        handed_over.wait()
        with lock:
            # Once the run is given up, the agent must not start any more.
            if not accepted or abandoned:
                return None, None, 0.0
            begun = True
        # Timed here, so that waiting for a free thread doesn't count. Caught
        # here, because a future can't carry StopIteration.
        started = time.perf_counter()
        # The loop may be closed by now, if nobody waited for this thread.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_mark, began, started)
        try:
            reply, failure = func(messages), None
        except (Exception, asyncio.CancelledError) as exc:
            reply, failure = None, exc
        seconds = time.perf_counter() - started
        if _is_coroutine(reply):
            with lock:
                if abandoned:
                    cast("Coroutine[Any, Any, Any]", reply).close()
                else:
                    unawaited.append(cast("Coroutine[Any, Any, Any]", reply))
        return reply, failure, seconds

    try:
        # The context is copied, so tools still find this run's recorder.
        context = contextvars.copy_context()
        future = loop.run_in_executor(executor, context.run, call)
        accepted = True
    except RuntimeError as exc:
        raise AgentRunError(_NOT_STARTED) from exc
    finally:
        handed_over.set()

    try:
        return await future
    except RuntimeError as exc:
        # From the pool, which broke: `call` catches what the agent raises.
        raise AgentRunError(_NOT_STARTED) from exc
    except asyncio.CancelledError as exc:
        # Nobody will await a coroutine the thread returns: close it, or Python warns.
        with lock:
            abandoned = True
            for coroutine in unawaited:
                coroutine.close()
        # The pool dropped the queued run. If it was the caller who cancelled,
        # `_supervised` raises that instead.
        if not begun:
            raise AgentRunError(_NOT_STARTED) from exc
        raise


async def _invoke(
    func: Callable[[list[dict[str, Any]]], Any],
    messages: Any,
    executor: Executor | None,
    began: asyncio.Future[float],
) -> _Attempt:
    """Call a sync or async agent once. Raises only if it was not its own doing."""
    is_async = inspect.iscoroutinefunction(func)
    reply: object = None
    seconds = 0.0
    if not is_async:
        # Outside the `try` below: an AgentRunError from here is not a crash.
        reply, failure, seconds = await _call_in_thread(func, messages, executor, began)
        if failure is not None:
            return None, failure, seconds
    try:
        if is_async:
            _mark(began, time.perf_counter())
            reply = func(messages)
        if _is_coroutine(reply):
            started = time.perf_counter()
            try:
                reply = await cast("Coroutine[Any, Any, object]", reply)
            finally:
                seconds += time.perf_counter() - started
    except (Exception, asyncio.CancelledError) as exc:
        return None, exc, seconds
    return reply, None, seconds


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
        input raises ValueError before the agent is called, and AgentRunError
        means it could not be started.
        """
        return await run_agent(self, messages, test_id=test_id, run_index=run_index)


def _forget(task: asyncio.Task[None]) -> None:
    _abandoned.discard(task)
    if not task.cancelled():
        task.exception()  # or asyncio reports that nobody retrieved it


async def _wait_for_agent(
    running: asyncio.Task[None],
    began: asyncio.Future[float],
    timeout_s: float | None,
    cleanup_s: float | None,
) -> tuple[asyncio.CancelledError | None, float | None]:
    """Wait for the agent, and cancel it if the caller does or its time is up.

    Returns the caller's cancellation and, if the time ran out, the seconds the
    agent had. The task is still running if it didn't clean up in `cleanup_s`.
    """
    cancellation: asyncio.CancelledError | None = None
    had: float | None = None
    # Set once the agent is cancelled: when we stop waiting for it.
    give_up_at: float | None = None
    # `wait` never raises what the task did.
    while not running.done():
        waiting: list[asyncio.Future[Any]] = [running]
        wake_at = give_up_at
        if give_up_at is None and timeout_s is not None:
            # The agent's time only runs once it began, not while it waits for a thread.
            if began.done():
                wake_at = began.result() + timeout_s
            else:
                waiting.append(began)
        left = None
        if wake_at is not None and wake_at < math.inf:
            left = max(wake_at - time.perf_counter(), 0)
        try:
            await asyncio.wait(waiting, timeout=left, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError as exc:
            cancellation = exc
        else:
            if running.done() or wake_at is None or time.perf_counter() < wake_at:
                continue
            if give_up_at is not None:
                break
            had = time.perf_counter() - began.result()
        running.cancel()
        if give_up_at is None:
            give_up_at = math.inf if cleanup_s is None else time.perf_counter() + cleanup_s
    return cancellation, had


async def _supervised(
    func: Callable[[list[dict[str, Any]]], Any],
    messages: Any,
    executor: Executor | None,
    timeout_s: float | None,
    cleanup_s: float | None,
) -> _Attempt:
    """Run the agent in a task of its own, to know who asked for a cancellation.

    What the agent cancels is that task. Only the caller can cancel ours, so a
    CancelledError while we wait is always the caller's.
    """
    began: asyncio.Future[float] = asyncio.get_running_loop().create_future()
    # Kept if the task is cancelled before it could start.
    attempt: _Attempt = (None, asyncio.CancelledError(), 0.0)
    raised: BaseException | None = None
    abandoned = False

    async def call_agent() -> None:
        # Kept in variables, not as the task's result: a task that cancels
        # itself and returns loses its result, and a KeyboardInterrupt raised
        # by a task would stop the event loop before the caller sees it.
        nonlocal attempt, raised
        try:
            attempt = await _invoke(func, messages, executor, began)
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            raised = exc
            # Nobody is left to hand a Ctrl+C or an exit to, so don't swallow it.
            if abandoned and not isinstance(exc, Exception):
                raise

    running = asyncio.create_task(call_agent())
    cancellation, had = await _wait_for_agent(running, began, timeout_s, cleanup_s)
    if not running.done():
        abandoned = True
        _abandoned.add(running)
        running.add_done_callback(_forget)

    # KeyboardInterrupt and SystemExit come before anything else.
    if raised is not None and not isinstance(raised, Exception):
        raise raised
    if cancellation is not None:
        raise cancellation
    # An agent that blocked the event loop can end late without having been cancelled.
    if had is None and timeout_s is not None and attempt[2] > timeout_s:
        had = attempt[2]
    if had is not None:
        return None, TimeoutError(f"the agent took longer than {timeout_s:g} s"), had
    if raised is not None:
        raise raised
    return attempt


async def run_agent(
    agent: AgentRun[..., Any],
    messages: list[dict[str, Any]],
    *,
    test_id: str | None = None,
    run_index: int | None = None,
    timeout_s: float | None = None,
    cleanup_s: float | None = None,
    executor: Executor | None = None,
) -> Conversation:
    """`AgentRun.run` with the limits the runner needs. Not public API.

    After `timeout_s` of its own time the agent is cancelled and the run is an
    errored one. A cancelled agent may clean up for `cleanup_s` (None: as long as
    it takes) before we stop waiting. Sync agents run on `executor`.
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

    func = cast("Callable[[list[dict[str, Any]]], Any]", agent._func)
    with recording(RunInfo(test_id=test_id, run_index=run_index)) as recorder:
        reply, failure, seconds = await _supervised(func, messages, executor, timeout_s, cleanup_s)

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
        agent_version=clean_text(agent.version),
        test_id=test_id,
        run_index=run_index,
        turns=turns,
        outcome=Outcome(ended_by="agent" if error is None else "error", error=error),
        cost_usd=recorder.cost_usd(),
        cost_simulated=recorder.cost_simulated(),
    )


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


def current_run() -> RunInfo | None:
    """Which run we are in, or None outside a run.

    For seeding a simulated agent's randomness, or for logging. Don't let the agent
    behave differently per test: it would no longer be the agent you ship, and the
    verdict would be meaningless.
    """
    recorder = current()
    return None if recorder is None else recorder.run


def record_usage(
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
    simulated: bool = False,
) -> None:
    """Add tokens and cost to the current run. Does nothing outside a run.

    Pass `simulated=True` if the cost is made up, so that it isn't read as money spent.
    """
    recorder = current()
    if recorder is not None:
        recorder.add_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            simulated=simulated,
        )
