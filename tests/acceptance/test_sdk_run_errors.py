"""Acceptance tests for spec 002, rule 5: who is to blame when a run goes wrong.

Three cases must never be mixed up:
- the agent could not be started (thread pool gone): `.run` raises AgentRunError
- the agent crashed, even with its own CancelledError: `.run` returns a Conversation
- the caller cancelled the run: `.run` raises CancelledError
"""

import asyncio
import contextlib
import logging
import re
import threading
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.thread import BrokenThreadPool
from typing import Any, TypeVar

import pytest

import agenttrial
from agenttrial import Conversation, TokenUsage

TIMEOUT = 5  # only reached when something is stuck
RUNS = 20

Messages = list[dict[str, Any]]
T = TypeVar("T")

# What the standard library says when a thread pool takes no more work.
POOL_MESSAGES = [
    "Executor shutdown has been called",
    "cannot schedule new futures after shutdown",
    "can't start new thread",
]


def loose(value: Any) -> Any:
    """Hide a type from pyright, for shapes it can't follow."""
    return value


def hello(text: str = "Hi") -> Messages:
    return [{"role": "user", "text": text}]


async def in_own_task(work: Coroutine[Any, Any, T]) -> T:
    """Run `work` as its own caller, so that a stray cancellation can't hit the test."""
    task = asyncio.create_task(work)
    await asyncio.wait({task}, timeout=TIMEOUT)
    if not task.done():
        task.cancel()
        pytest.fail("the run is stuck")
    assert not task.cancelled(), "CancelledError escaped, but the caller cancelled nothing"
    return task.result()


def cancel_requests() -> int:
    task = asyncio.current_task()
    assert task is not None
    return task.cancelling()


@agenttrial.tool
def lookup(key: str) -> str:
    return key.upper()


def record_something(key: str = "t1") -> None:
    lookup(key)
    agenttrial.record_usage(input_tokens=7, output_tokens=3, cost_usd=0.5)


def assert_recorded(conv: Conversation, key: str = "t1") -> None:
    """Everything from `record_something(key)` is there, and nothing else."""
    turn = conv.turns[-1]
    assert [(c.name, c.args, c.result) for c in turn.tool_calls] == [
        ("lookup", {"key": key}, key.upper())
    ]
    assert turn.tokens == TokenUsage(input=7, output=3)
    assert conv.cost_usd == 0.5
    assert Conversation.from_json(conv.to_json()) == conv


def assert_crashed(conv: Conversation, error: str) -> None:
    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error is not None
    assert conv.outcome.error.startswith(error)


def assert_replied(conv: Conversation, reply: str = "done") -> None:
    assert conv.outcome.error is None, conv.outcome.error
    assert conv.outcome.ended_by == "agent"
    assert conv.turns[-1].text == reply


async def handle_failed_group() -> None:
    """Handle a failed TaskGroup that was not awaiting anything in its body.

    On Python 3.11 and 3.12 this leaves a cancellation request on the current task.
    """

    async def boom() -> None:
        raise ValueError("x")

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(boom())
    except* ValueError:
        pass


def make_agent(body: Callable[[Messages], Coroutine[Any, Any, str]], shape: str) -> Any:
    """`body` as an async agent, or behind a sync function that returns its coroutine."""

    async def async_bot(messages: Messages) -> str:
        return await body(messages)

    def returns_coroutine(messages: Messages) -> object:
        return body(messages)

    func = async_bot if shape == "async" else returns_coroutine
    return loose(agenttrial.agent(version="v1"))(func)


both_shapes = pytest.mark.parametrize("shape", ["async", "returns_coroutine"])


# A. The agent could not be started


class BrokenPool(ThreadPoolExecutor):
    """A pool that can't start a thread for new work."""

    def __init__(self, error: RuntimeError) -> None:
        super().__init__(max_workers=1)
        self.error = error

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Future[Any]:
        raise self.error


class QueueThenFailPool(ThreadPoolExecutor):
    """Fails like the real pool does when the system is out of threads.

    `ThreadPoolExecutor.submit` queues the work first and starts a thread second. If
    that raises, a worker that is still alive picks the queued work up later.
    """

    broken = False

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Future[Any]:
        future = super().submit(fn, *args, **kwargs)
        if self.broken:
            raise RuntimeError("can't start new thread")
        return future


def make_sync_agent(called: list[Messages]) -> Any:
    @agenttrial.agent(version="v1")
    def sync_bot(messages: Messages) -> str:
        called.append(messages)
        return "done"

    return sync_bot


async def run_that_cannot_start(bot: Any) -> RuntimeError:
    """Run `bot` and return the AgentRunError, after checking its message."""
    # RuntimeError first, so that a missing AgentRunError doesn't hide what .run did.
    with pytest.raises(RuntimeError) as caught:
        await asyncio.wait_for(bot.run(hello()), TIMEOUT)
    assert isinstance(caught.value, agenttrial.AgentRunError)
    # "the agent was not started", "the agent could not be started", ...
    assert caught.match(r"(?i)\bagent\b.*\bnot (be )?started\b")
    return caught.value


def test_agent_run_error_is_a_public_runtime_error():
    assert "AgentRunError" in agenttrial.__all__
    assert issubclass(agenttrial.AgentRunError, RuntimeError)
    assert agenttrial.AgentRunError is not RuntimeError


@pytest.mark.parametrize("pool_used_before", [False, True])
async def test_sync_agent_after_pool_shutdown_raises_agent_run_error(pool_used_before: bool):
    called: list[Messages] = []
    if pool_used_before:
        await asyncio.to_thread(int)
    await asyncio.get_running_loop().shutdown_default_executor()

    error = await run_that_cannot_start(make_sync_agent(called))

    assert type(error.__cause__) is RuntimeError
    assert "shutdown" in str(error.__cause__)
    assert called == []


async def test_sync_agent_when_no_thread_can_start_raises_agent_run_error():
    called: list[Messages] = []
    original = RuntimeError("can't start new thread")
    asyncio.get_running_loop().set_default_executor(BrokenPool(original))

    error = await run_that_cannot_start(make_sync_agent(called))

    assert error.__cause__ is original
    assert called == []


async def test_agent_that_was_reported_as_not_started_is_not_called_later():
    called: list[Messages] = []
    release = threading.Event()
    pool = QueueThenFailPool(max_workers=1)
    asyncio.get_running_loop().set_default_executor(pool)
    busy = pool.submit(release.wait, TIMEOUT)
    pool.broken = True
    try:
        await run_that_cannot_start(make_sync_agent(called))
    finally:
        release.set()
        # Returns when the worker has gone through everything that was queued.
        pool.shutdown(wait=True)

    assert busy.result() is True
    assert called == []


async def test_async_agent_still_runs_after_pool_shutdown():
    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        record_something()
        await asyncio.sleep(0)
        return "done"

    await asyncio.get_running_loop().shutdown_default_executor()
    conv = await in_own_task(bot.run(hello()))

    assert_replied(conv)
    assert_recorded(conv)


@pytest.mark.parametrize("message", POOL_MESSAGES)
async def test_sync_agent_that_raises_a_pool_error_itself_is_a_crash(message: str):
    @agenttrial.agent(version="v1")
    def bot(messages: Messages) -> str:
        record_something()
        raise RuntimeError(message)

    conv = await in_own_task(bot.run(hello()))

    assert_crashed(conv, f"RuntimeError: {message}")
    assert_recorded(conv)


@both_shapes
async def test_agent_whose_own_to_thread_call_fails_is_a_crash(shape: str):
    async def body(messages: Messages) -> str:
        record_something()
        # Inside the agent, so that the second shape can still be started.
        await asyncio.get_running_loop().shutdown_default_executor()
        await asyncio.to_thread(int)
        return "not reached"

    conv = await in_own_task(make_agent(body, shape).run(hello()))

    assert_crashed(conv, "RuntimeError: ")
    assert_recorded(conv)


async def test_inner_agent_that_cannot_start_is_a_crash_of_the_outer_agent():
    called: list[Messages] = []
    inner = make_sync_agent(called)

    @agenttrial.agent(version="v1")
    async def outer(messages: Messages) -> str:
        record_something()
        return (await inner.run(messages)).turns[-1].text

    await asyncio.get_running_loop().shutdown_default_executor()
    conv = await in_own_task(outer.run(hello()))

    assert_crashed(conv, "AgentRunError: ")
    assert_recorded(conv)
    assert called == []


# A2. The thread pool took the work, but the agent has not started yet


class WatchedPool(ThreadPoolExecutor):
    """A real pool with one worker that tells when it has accepted a run."""

    def __init__(self, initializer: Callable[[], object] | None = None) -> None:
        super().__init__(max_workers=1, initializer=initializer)
        self.accepted = asyncio.Event()

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Future[Any]:
        future = super().submit(fn, *args, **kwargs)
        self.accepted.set()  # asyncio submits from the event loop's own thread
        return future

    async def wait_until_accepted(self) -> None:
        await asyncio.wait_for(self.accepted.wait(), TIMEOUT)

    def drop_queued(self) -> None:
        self.shutdown(wait=False, cancel_futures=True)


@contextlib.contextmanager
def busy_default_pool() -> Iterator[tuple[WatchedPool, threading.Event]]:
    """A default executor whose only worker is busy until the event is set."""
    started, release = threading.Event(), threading.Event()

    def block() -> None:
        started.set()
        release.wait(TIMEOUT * 2)

    pool = WatchedPool()
    asyncio.get_running_loop().set_default_executor(pool)
    try:
        pool.submit(block)
        # Otherwise `block` could still be in the queue, and be dropped with the run.
        assert started.wait(TIMEOUT)
        pool.accepted.clear()
        yield pool, release
    finally:
        release.set()
        # Returns when the worker has gone through everything that was queued.
        pool.shutdown(wait=True)


async def expect_not_started(run: Coroutine[Any, Any, Conversation]) -> None:
    """Await `run` in the current task, and check that it raises a full AgentRunError."""
    try:
        conv = await run
    except RuntimeError as exc:
        error = exc
    else:
        pytest.fail(f"the run was recorded instead of raising AgentRunError: {conv.outcome}")
    assert isinstance(error, agenttrial.AgentRunError), repr(error)
    assert re.search(r"(?i)\bagent\b.*\bnot (be )?started\b", str(error))
    assert error.__cause__ is not None


@pytest.mark.parametrize("earlier_cancellations", [0, 1])
async def test_queued_run_dropped_by_pool_shutdown_raises_agent_run_error(
    earlier_cancellations: int,
):
    called: list[Messages] = []
    bot = make_sync_agent(called)

    async def caller() -> None:
        task = asyncio.current_task()
        assert task is not None
        for _ in range(earlier_cancellations):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.sleep(TIMEOUT)
        await expect_not_started(bot.run(hello()))
        assert cancel_requests() == earlier_cancellations

    with busy_default_pool() as (pool, _):
        running = asyncio.create_task(in_own_task(caller()))
        await pool.wait_until_accepted()
        pool.drop_queued()
        await running

    assert called == []


async def test_queued_run_survives_a_plain_pool_shutdown():
    called: list[Messages] = []
    bot = make_sync_agent(called)

    with busy_default_pool() as (pool, release):
        running = asyncio.create_task(in_own_task(bot.run(hello())))
        await pool.wait_until_accepted()
        pool.shutdown(wait=False)
        release.set()
        conv = await running

    assert_replied(conv)
    assert called == [hello()]


async def test_pool_that_breaks_after_accepting_the_run_raises_agent_run_error(
    caplog: pytest.LogCaptureFixture,
):
    # The pool logs the initializer's traceback, which is only noise here.
    caplog.set_level(logging.CRITICAL + 1, logger="concurrent.futures")
    called: list[Messages] = []
    bot = make_sync_agent(called)
    release = threading.Event()

    def broken_initializer() -> None:
        release.wait(TIMEOUT * 2)
        raise ValueError("no worker for you")

    pool = WatchedPool(broken_initializer)
    asyncio.get_running_loop().set_default_executor(pool)
    try:
        first = asyncio.create_task(in_own_task(expect_not_started(bot.run(hello()))))
        await pool.wait_until_accepted()
        release.set()
        await first
        # Now the pool is known to be broken, and refuses the work right away.
        await in_own_task(expect_not_started(bot.run(hello())))
    finally:
        release.set()
        pool.shutdown(wait=True)

    assert called == []


@pytest.mark.parametrize("pool_drop", ["none", "before_cancel", "after_cancel"])
async def test_caller_cancelling_a_queued_run_gets_cancelled_error(pool_drop: str):
    called: list[Messages] = []
    bot = make_sync_agent(called)

    with busy_default_pool() as (pool, _):
        task = asyncio.create_task(bot.run(hello()))
        await pool.wait_until_accepted()
        # No await in between, so that the run sees both at once.
        if pool_drop == "before_cancel":
            pool.drop_queued()
        task.cancel()
        if pool_drop == "after_cancel":
            pool.drop_queued()
        await asyncio.wait({task}, timeout=TIMEOUT)

        assert task.done(), "the run is stuck"
        assert task.cancelled(), "the caller's cancellation was swallowed"

    # The worker is through its queue by now, so a late call would show up.
    assert called == []


@pytest.mark.parametrize("pool_shut_down", [False, True])
@pytest.mark.parametrize(
    "error",
    [BrokenThreadPool("own"), asyncio.CancelledError("own"), FutureCancelledError("own")],
    ids=["BrokenThreadPool", "asyncio.CancelledError", "futures.CancelledError"],
)
async def test_started_sync_agent_that_raises_a_pool_like_error_is_a_crash(
    error: BaseException, pool_shut_down: bool
):
    pool = WatchedPool()
    asyncio.get_running_loop().set_default_executor(pool)

    @agenttrial.agent(version="v1")
    def bot(messages: Messages) -> str:
        record_something()
        if pool_shut_down:
            pool.drop_queued()  # doesn't touch this run: it has started
        raise error

    conv = await in_own_task(bot.run(hello()))

    assert_crashed(conv, f"{type(error).__name__}: own")
    assert_recorded(conv)


# B. The agent's own CancelledError is a crash


async def raise_after_failed_group(messages: Messages) -> str:
    record_something()
    await handle_failed_group()
    raise asyncio.CancelledError("own")


async def cancel_itself(messages: Messages) -> str:
    record_something()
    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    await asyncio.sleep(TIMEOUT)  # raises at once
    return "not reached"


async def cancel_itself_after_failed_group(messages: Messages) -> str:
    await handle_failed_group()
    return await cancel_itself(messages)


own_cancellations = pytest.mark.parametrize(
    "body", [raise_after_failed_group, cancel_itself, cancel_itself_after_failed_group]
)


@both_shapes
@own_cancellations
async def test_own_cancelled_error_is_a_crash(body: Any, shape: str):
    conv = await in_own_task(make_agent(body, shape).run(hello()))

    assert_crashed(conv, "CancelledError: ")
    assert_recorded(conv)


@both_shapes
async def test_own_cancelled_error_keeps_its_message(shape: str):
    conv = await in_own_task(make_agent(raise_after_failed_group, shape).run(hello()))

    assert conv.outcome.error == "CancelledError: own"


@both_shapes
async def test_handled_failed_group_then_reply_is_a_normal_run(shape: str):
    async def body(messages: Messages) -> str:
        record_something()
        await handle_failed_group()
        await asyncio.sleep(0)
        return "done"

    async def caller() -> Conversation:
        before = cancel_requests()
        conv = await make_agent(body, shape).run(hello())
        assert cancel_requests() == before, "the run left a cancellation on its caller"
        return conv

    conv = await in_own_task(caller())

    assert_replied(conv)
    assert_recorded(conv)


@both_shapes
@own_cancellations
async def test_caller_is_unaffected_by_the_agents_own_cancellation(body: Any, shape: str):
    bot = make_agent(body, shape)

    async def caller() -> list[Conversation]:
        convs: list[Conversation] = []
        for _ in range(2):
            convs.append(await bot.run(hello()))
            assert cancel_requests() == 0, "the run left a cancellation on its caller"
            await asyncio.sleep(0.001)
        return convs

    for conv in await in_own_task(caller()):
        assert_crashed(conv, "CancelledError: ")
        assert_recorded(conv)


@own_cancellations
async def test_caller_that_survived_a_cancellation_before_still_gets_the_crash(body: Any):
    bot = make_agent(body, "async")

    async def caller() -> Conversation:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(TIMEOUT)
        assert cancel_requests() == 1
        conv = await bot.run(hello())
        assert cancel_requests() == 1
        return conv

    conv = await in_own_task(caller())

    assert_crashed(conv, "CancelledError: ")
    assert_recorded(conv)


# C. The caller's cancellation still works


class WaitingAgent:
    """Runs until it is cancelled, and notes how that went."""

    def __init__(self, shape: str, *, after_failed_group: bool) -> None:
        self.after_failed_group = after_failed_group
        self.waiting = asyncio.Event()
        self.events: list[str] = []
        self.bot = make_agent(self._body, shape)

    async def _body(self, messages: Messages) -> str:
        if self.after_failed_group:
            await handle_failed_group()
        self.waiting.set()
        try:
            await asyncio.sleep(TIMEOUT * 2)
        except asyncio.CancelledError:
            self.events.append("cancelled")
            raise
        finally:
            await asyncio.sleep(0.02)
            self.events.append("cleaned up")
        return "not reached"


with_and_without_failed_group = pytest.mark.parametrize(
    "after_failed_group", [False, True], ids=["plain", "after_failed_group"]
)


@both_shapes
@with_and_without_failed_group
async def test_caller_cancellation_raises_after_the_agents_cleanup(
    after_failed_group: bool, shape: str
):
    agent = WaitingAgent(shape, after_failed_group=after_failed_group)
    events_when_raised: list[str] = []

    async def caller() -> None:
        try:
            await agent.bot.run(hello())
        finally:
            events_when_raised.extend(agent.events)

    task = asyncio.create_task(caller())
    await asyncio.wait_for(agent.waiting.wait(), TIMEOUT)
    task.cancel()
    await asyncio.wait({task}, timeout=TIMEOUT)

    assert task.done(), "the run is stuck"
    assert task.cancelled(), "the caller's cancellation was swallowed"
    assert events_when_raised == ["cancelled", "cleaned up"]


async def with_timeout(run: Coroutine[Any, Any, object], seconds: float) -> None:
    async with asyncio.timeout(seconds):
        await run


async def with_wait_for(run: Coroutine[Any, Any, object], seconds: float) -> None:
    await asyncio.wait_for(run, seconds)


both_limits = pytest.mark.parametrize("limit", [with_timeout, with_wait_for])


@both_limits
@both_shapes
@with_and_without_failed_group
async def test_time_limit_around_a_run_gives_timeout_error(
    after_failed_group: bool, shape: str, limit: Any
):
    agent = WaitingAgent(shape, after_failed_group=after_failed_group)

    async def caller() -> None:
        with pytest.raises(TimeoutError):
            await limit(agent.bot.run(hello()), 0.1)
        assert cancel_requests() == 0

    await in_own_task(caller())
    assert agent.events == ["cancelled", "cleaned up"]


@both_limits
async def test_time_limit_around_a_sync_agent_gives_timeout_error(limit: Any):
    release = threading.Event()

    @agenttrial.agent(version="v1")
    def bot(messages: Messages) -> str:
        release.wait(TIMEOUT)
        return "too late"

    async def caller() -> None:
        with pytest.raises(TimeoutError):
            await limit(bot.run(hello()), 0.05)
        assert cancel_requests() == 0

    try:
        await in_own_task(caller())
    finally:
        release.set()


async def test_20_concurrent_runs_with_crashes_stay_separated():
    all_started = asyncio.Event()
    started: list[str] = []

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        key = messages[0]["text"]
        started.append(key)
        if len(started) == RUNS:
            all_started.set()
        await all_started.wait()  # so that the runs really overlap
        record_something(key)
        await handle_failed_group()
        kind = int(key[1:]) % 3
        if kind == 0:
            raise asyncio.CancelledError(key)
        if kind == 1:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
        await asyncio.sleep(0)
        return key

    async def caller() -> list[Conversation]:
        # Called from one task each, as gather does, and all from the same loop.
        return await asyncio.gather(*(bot.run(hello(f"k{i}")) for i in range(RUNS)))

    convs = await in_own_task(caller())

    assert len(convs) == RUNS
    for i, conv in enumerate(convs):
        assert_recorded(conv, f"k{i}")
        if i % 3 == 0:
            assert conv.outcome.error == f"CancelledError: k{i}"
        elif i % 3 == 1:
            assert_crashed(conv, "CancelledError: ")
        else:
            assert_replied(conv, f"k{i}")


# End to end: one caller goes through every case in a row


async def test_e2e_one_caller_runs_good_and_bad_agents_in_a_row():
    called: list[Messages] = []
    sync_bot = make_sync_agent(called)

    @agenttrial.agent(version="v1")
    async def good_bot(messages: Messages) -> str:
        record_something()
        return "done"

    async def caller() -> None:
        assert_replied(await sync_bot.run(hello()))
        for body in (raise_after_failed_group, cancel_itself):
            crash = await make_agent(body, "async").run(hello())
            assert_crashed(crash, "CancelledError: ")
            assert_recorded(crash)
            good = await good_bot.run(hello())
            assert_replied(good)
            assert_recorded(good)

        slow = WaitingAgent("async", after_failed_group=True)
        with pytest.raises(TimeoutError):
            await with_timeout(slow.bot.run(hello()), 0.05)

        await asyncio.get_running_loop().shutdown_default_executor()
        await run_that_cannot_start(sync_bot)
        assert_replied(await good_bot.run(hello()))
        assert cancel_requests() == 0

    await in_own_task(caller())
    assert len(called) == 1
