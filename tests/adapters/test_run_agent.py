"""The time limits of `run_agent`, which the runner uses."""

import asyncio
import contextlib
import gc
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from agenttrial import agent, record_usage, tool
from agenttrial.adapters import sdk
from agenttrial.adapters.sdk import run_agent

Messages = list[dict[str, Any]]


async def never() -> None:
    await asyncio.Event().wait()


@tool
async def stuck_tool() -> None:
    await never()


async def test_a_timeout_keeps_what_was_recorded():
    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        record_usage(input_tokens=3, output_tokens=2, cost_usd=0.5)
        await stuck_tool()
        return "done"

    conv = await run_agent(bot, [], timeout_s=0.05)

    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error == "TimeoutError: the agent took longer than 0.05 s"
    turn = conv.turns[-1]
    assert [(c.name, c.error) for c in turn.tool_calls] == [("stuck_tool", "CancelledError: ")]
    assert turn.tokens is not None and turn.tokens.input == 3
    assert conv.cost_usd == 0.5
    assert turn.latency_ms is not None and 40 <= turn.latency_ms < 1000


@pytest.mark.parametrize("ending", ["reply", "raise"])
async def test_whatever_happens_after_the_timeout_it_stays_a_timeout(ending: str):
    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        try:
            await never()
        except asyncio.CancelledError:
            if ending == "raise":
                raise RuntimeError("cleanup failed") from None
        return "late"

    conv = await run_agent(bot, [], timeout_s=0.02)

    assert conv.outcome.error is not None and conv.outcome.error.startswith("TimeoutError: ")
    assert conv.turns[-1].text == ""


async def test_ctrl_c_during_the_cleanup_wins():
    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        try:
            await never()
        finally:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        await run_agent(bot, [], timeout_s=0.02)


async def test_an_agent_that_blocks_the_loop_past_its_time_is_a_timeout():
    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        time.sleep(0.05)
        return "late"

    conv = await run_agent(bot, [], timeout_s=0.01)

    assert conv.outcome.error is not None and conv.outcome.error.startswith("TimeoutError: ")


async def test_timeouts_of_the_agent_itself_are_its_own():
    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        try:
            async with asyncio.timeout(0.01):
                await never()
        except TimeoutError:
            if messages:
                return "handled"
            raise
        return "unreachable"

    handled = await run_agent(bot, [{"role": "user", "text": "hi"}], timeout_s=5)
    crashed = await run_agent(bot, [], timeout_s=5)

    assert handled.turns[-1].text == "handled"
    assert crashed.outcome.error == "TimeoutError: "


@pytest.mark.parametrize("is_async", [False, True])
async def test_huge_limits_work(is_async: bool):
    def reply(messages: Messages) -> str:
        return "ok"

    async def async_reply(messages: Messages) -> str:
        await asyncio.sleep(0)
        return "ok"

    bot = agent(version="v1")(async_reply if is_async else reply)

    conv = await run_agent(bot, [], timeout_s=1e300, cleanup_s=1e300)

    assert conv.turns[-1].text == "ok"


async def test_a_stuck_thread_is_not_waited_for_and_changes_nothing():
    release, finished = threading.Event(), threading.Event()

    @tool
    def block() -> None:
        release.wait(5)

    @agent(version="v1")
    def bot(messages: Messages) -> str:
        try:
            block()
            record_usage(cost_usd=1.0)
            return "late"
        finally:
            finished.set()

    with ThreadPoolExecutor(1) as pool:
        try:
            conv = await run_agent(bot, [], timeout_s=0.05, executor=pool)
            before = conv.model_copy(deep=True)
        finally:
            release.set()
    assert finished.is_set()

    assert conv == before
    assert conv.outcome.error is not None and conv.outcome.error.startswith("TimeoutError: ")
    assert [(c.name, c.latency_ms) for c in conv.turns[-1].tool_calls] == [("block", None)]
    assert conv.cost_usd is None


async def test_waiting_for_a_thread_is_not_the_agents_time():
    release = threading.Event()

    @agent(version="v1")
    def bot(messages: Messages) -> str:
        return threading.current_thread().name

    with ThreadPoolExecutor(1, thread_name_prefix="mine") as pool:
        try:
            pool.submit(release.wait, 5)
            asyncio.get_running_loop().call_later(0.3, release.set)
            conv = await run_agent(bot, [], timeout_s=0.2, executor=pool)
        finally:
            release.set()

    assert conv.outcome.ended_by == "agent"
    assert conv.turns[-1].text.startswith("mine")
    assert conv.turns[-1].latency_ms is not None and conv.turns[-1].latency_ms < 200


async def test_a_cancelled_agent_may_clean_up_in_time():
    cleaned = False

    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        nonlocal cleaned
        try:
            await never()
        finally:
            await asyncio.sleep(0.02)
            record_usage(cost_usd=0.25)
            cleaned = True
        return "unreachable"

    conv = await run_agent(bot, [], timeout_s=0.02, cleanup_s=5)

    assert cleaned
    assert conv.cost_usd == 0.25


def stubborn(started: asyncio.Event, release: asyncio.Event, ending: str = "raise"):
    """An agent that ignores being cancelled until it is released."""

    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        started.set()
        while not release.is_set():
            with contextlib.suppress(asyncio.CancelledError):
                await release.wait()
        record_usage(cost_usd=1.0)
        if ending == "interrupt":
            raise KeyboardInterrupt
        raise RuntimeError("too late")

    return bot


async def finish_abandoned(release: asyncio.Event) -> None:
    tasks = list(sdk._abandoned)
    release.set()
    await asyncio.wait(tasks)
    await asyncio.sleep(0)  # the done callbacks


async def test_an_agent_that_will_not_stop_is_abandoned(caplog: pytest.LogCaptureFixture):
    release = asyncio.Event()
    bot = stubborn(asyncio.Event(), release)

    with caplog.at_level(logging.DEBUG):
        try:
            conv = await run_agent(bot, [], timeout_s=0.02, cleanup_s=0.02)
            before = conv.model_copy(deep=True)
            gc.collect()
            assert len(sdk._abandoned) == 1
        finally:
            await finish_abandoned(release)
        gc.collect()

    assert not sdk._abandoned
    assert conv == before
    assert conv.cost_usd is None
    assert conv.outcome.error is not None and conv.outcome.error.startswith("TimeoutError: ")
    assert "never retrieved" not in caplog.text
    assert "was destroyed" not in caplog.text


async def test_the_callers_cancellation_does_not_wait_longer_than_the_cleanup():
    started, release = asyncio.Event(), asyncio.Event()
    running = asyncio.create_task(run_agent(stubborn(started, release), [], cleanup_s=0.02))
    try:
        await started.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    finally:
        await finish_abandoned(release)


async def test_a_cancellation_during_the_cleanup_of_a_timeout_still_raises():
    cleaning, release = asyncio.Event(), asyncio.Event()

    @agent(version="v1")
    async def bot(messages: Messages) -> str:
        try:
            await never()
        except asyncio.CancelledError:
            cleaning.set()
            await release.wait()
        return "unreachable"

    running = asyncio.create_task(run_agent(bot, [], timeout_s=0.02))
    await cleaning.wait()
    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await running


def test_a_ctrl_c_from_an_abandoned_agent_is_not_swallowed():
    async def main() -> None:
        release = asyncio.Event()
        bot = stubborn(asyncio.Event(), release, "interrupt")
        await run_agent(bot, [], timeout_s=0.02, cleanup_s=0)
        release.set()
        await never()

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(main())
