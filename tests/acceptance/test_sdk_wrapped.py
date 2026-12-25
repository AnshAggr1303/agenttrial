"""Acceptance tests for spec 002: callables that only turn out to be async when
called, latency behind a busy thread pool, and agents that raise CancelledError.

A sync decorator around an `async def` gives a sync function that returns a
coroutine. Developers put such decorators (retry, tracing) on tools and agents
all the time, so AgentTrial must look at what a call returns, not only at how
the function was written.

Test names start with the rule they prove.
"""

import asyncio
import functools
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

import agenttrial
from agenttrial import Conversation, TokenUsage, ToolCall

TIMEOUT = 10  # only reached when something is stuck

Messages = list[dict[str, Any]]


class WrappedError(Exception):
    pass


def loose(value: Any) -> Any:
    """Hide a type from pyright, which can't follow these wrappers."""
    return value


def hello() -> Messages:
    return [{"role": "user", "text": "Hi"}]


def passthrough(func: Callable[..., Any]) -> Any:
    """A typical third-party decorator: a sync wrapper, whatever it wraps."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    return wrapper


async def finish(run: Awaitable[Conversation]) -> Conversation:
    """Await a run with a time limit, and check it can be saved and loaded."""
    task = asyncio.ensure_future(run)
    done, _ = await asyncio.wait({task}, timeout=TIMEOUT)
    assert done, "the run is stuck"
    # Checked here, so that a CancelledError can't cancel the test itself.
    assert not task.cancelled(), ".run raised CancelledError, but nobody cancelled it"
    conv = task.result()
    assert Conversation.from_json(conv.to_json()) == conv
    return conv


async def finish_ok(run: Awaitable[Conversation]) -> Conversation:
    conv = await finish(run)
    # A failed assert inside an agent ends up here, as the run's error.
    assert conv.outcome.error is None, conv.outcome.error
    assert conv.outcome.ended_by == "agent"
    return conv


async def record(body: Callable[[], Awaitable[object]]) -> list[ToolCall]:
    """Run `body` as a plain async agent and return the recorded tool calls."""

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        await body()
        return "done"

    return (await finish_ok(bot.run(hello()))).turns[-1].tool_calls


# Rules 1 and 2: tools that return a coroutine


async def test_rule2_wrapped_async_tool_records_the_awaited_result():
    result = {"status": "ok"}

    @agenttrial.tool
    @passthrough
    async def refund(txn_id: str, amount: int) -> dict[str, str]:
        await asyncio.sleep(0)
        return result

    async def body() -> None:
        pending = refund("T1", amount=5)
        assert await pending is result
        # Like any coroutine: a second await is an error, not a second refund.
        with pytest.raises(RuntimeError):
            await pending

    [call] = await record(body)
    assert (call.name, call.args) == ("refund", {"txn_id": "T1", "amount": 5})
    assert (call.result, call.error) == ({"status": "ok"}, None)


async def test_rule2_wrapped_async_tool_error_is_recorded_and_reraised_unchanged():
    error = WrappedError("gateway down")

    @agenttrial.tool
    @passthrough
    async def refund(txn_id: str) -> None:
        await asyncio.sleep(0)
        raise error

    async def body() -> None:
        with pytest.raises(WrappedError) as caught:
            await refund("T1")
        assert caught.value is error

    [call] = await record(body)
    assert call.args == {"txn_id": "T1"}
    assert (call.result, call.error) == (None, "WrappedError: gateway down")
    assert call.latency_ms is not None


async def test_rule2_wrapped_async_tool_latency_covers_the_awaited_time():
    @agenttrial.tool
    @passthrough
    async def slow() -> None:
        await asyncio.sleep(0.05)

    async def body() -> None:
        await slow()

    [call] = await record(body)
    assert call.latency_ms is not None
    # Very wide on purpose: creating the coroutine alone takes about 0 ms.
    assert 25 <= call.latency_ms < 10_000


async def test_rule2_cancelled_wrapped_async_tool_is_recorded_with_an_error():
    started = asyncio.Event()

    @agenttrial.tool
    @passthrough
    async def stuck() -> None:
        started.set()
        await asyncio.Event().wait()

    async def body() -> None:
        # create_task only takes a real coroutine, which the undecorated tool gives.
        task = asyncio.create_task(stuck())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    [call] = await record(body)
    assert call.name == "stuck"
    assert call.error is not None
    assert call.error.startswith("CancelledError")


async def test_rule2_gathered_wrapped_async_tools_are_kept_in_start_order():
    last_done = asyncio.Event()

    @agenttrial.tool
    @passthrough
    async def step(number: int) -> int:
        # The first two calls can only finish after the last one has.
        if number == 3:
            last_done.set()
        else:
            await last_done.wait()
        return number * 10

    async def body() -> None:
        assert await asyncio.gather(step(1), step(2), step(3)) == [10, 20, 30]

    assert [(call.args, call.result) for call in await record(body)] == [
        ({"number": 1}, 10),
        ({"number": 2}, 20),
        ({"number": 3}, 30),
    ]


async def test_rule2_tool_object_with_an_async_call_method_is_recorded():
    error = WrappedError("gateway down")
    result = {"status": "ok"}

    class Refund:
        async def __call__(self, txn_id: str) -> dict[str, str]:
            await asyncio.sleep(0)
            if txn_id == "bad":
                raise error
            return result

    refund = loose(agenttrial.tool(name="refund"))(Refund())

    async def body() -> None:
        assert await refund("T1") is result
        with pytest.raises(WrappedError) as caught:
            await refund("bad")
        assert caught.value is error

    assert [(call.name, call.args, call.result, call.error) for call in await record(body)] == [
        ("refund", {"txn_id": "T1"}, {"status": "ok"}, None),
        ("refund", {"txn_id": "bad"}, None, "WrappedError: gateway down"),
    ]


async def test_rule2_async_agent_used_as_a_tool_records_its_reply():
    @agenttrial.agent(version="helper-v1")
    async def helper(messages: Messages) -> str:
        await asyncio.sleep(0)
        return "helper reply"

    ask_helper = loose(agenttrial.tool)(helper)

    async def body() -> None:
        assert await ask_helper(hello()) == "helper reply"

    [call] = await record(body)
    assert (call.name, call.args) == ("helper", {"messages": hello()})
    assert (call.result, call.error) == ("helper reply", None)


@pytest.mark.parametrize("shape", ["wrapped", "object"])
async def test_rule1_coroutine_returning_tool_is_unchanged_outside_a_run(shape: str):
    error = WrappedError("down")
    result = {"status": "ok"}

    async def check(txn_id: str) -> dict[str, str]:
        await asyncio.sleep(0)
        if txn_id == "bad":
            raise error
        return result

    class Check:
        async def __call__(self, txn_id: str) -> dict[str, str]:
            return await check(txn_id)

    tool = loose(agenttrial.tool)(passthrough(check) if shape == "wrapped" else Check())
    assert await tool("T1") is result
    with pytest.raises(WrappedError) as caught:
        await tool("bad")
    assert caught.value is error


@pytest.mark.parametrize("kind", ["task", "future"])
async def test_rule1_tool_that_returns_a_task_or_future_hands_back_that_object(kind: str):
    made: list[asyncio.Future[None]] = []

    async def wait_forever() -> None:
        await asyncio.Event().wait()

    @agenttrial.tool
    def start_job() -> asyncio.Future[None]:
        if kind == "task":
            made.append(asyncio.create_task(wait_forever()))
        else:
            made.append(asyncio.get_running_loop().create_future())
        return made[-1]

    async def body() -> None:
        job = start_job()
        assert job is made[0]
        # The agent may do anything a Task allows, such as giving up on it.
        assert job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job

    [call] = await record(body)
    assert call.name == "start_job"


# Rules 3 to 5: agents that return a coroutine


@pytest.mark.parametrize("shape", ["wrapped", "object"])
async def test_rule4_run_awaits_an_agent_that_returns_a_coroutine(shape: str):
    async def reply_to(messages: Messages) -> str:
        await asyncio.sleep(0)
        return f"You said {messages[0]['text']}"

    class Bot:
        async def __call__(self, messages: Messages) -> str:
            return await reply_to(messages)

    func = passthrough(reply_to) if shape == "wrapped" else Bot()
    conv = await finish_ok(loose(agenttrial.agent(version="v1"))(func).run(hello()))
    assert [(turn.role, turn.text) for turn in conv.turns] == [
        ("user", "Hi"),
        ("agent", "You said Hi"),
    ]


async def test_rule4_wrapped_async_agent_runs_on_the_event_loop_of_the_caller():
    # Clients made on the caller's loop break when they are used on another one.
    seen: list[tuple[object, int]] = []

    @agenttrial.agent(version="v1")
    @passthrough
    async def bot(messages: Messages) -> str:
        seen.append((asyncio.get_running_loop(), threading.get_ident()))
        return "done"

    await finish_ok(bot.run(hello()))
    assert seen == [(asyncio.get_running_loop(), threading.get_ident())]


async def test_rule4_wrapped_async_agent_latency_covers_the_awaited_time():
    @agenttrial.agent(version="v1")
    @passthrough
    async def bot(messages: Messages) -> str:
        await asyncio.sleep(0.05)
        return "done"

    latency = (await finish_ok(bot.run(hello()))).turns[-1].latency_ms
    assert latency is not None
    assert 25 <= latency < 10_000


async def test_e2e_wrapped_agent_with_wrapped_tools_gives_a_full_conversation():
    @agenttrial.tool
    def check(txn_id: str) -> str:
        return "failed"

    @agenttrial.tool
    @passthrough
    async def refund(txn_id: str, amount: int) -> dict[str, int]:
        await asyncio.sleep(0)
        agenttrial.record_usage(input_tokens=1, output_tokens=1)
        return {"refunded": amount}

    @agenttrial.agent(version="v2")
    @passthrough
    async def bot(messages: Messages) -> str:
        check("T1")
        done = await refund("T1", amount=1500)
        agenttrial.record_usage(input_tokens=10, output_tokens=2, cost_usd=0.5)
        return f"Refunded Rs {done['refunded']}"

    conv = await finish_ok(bot.run(hello(), test_id="late_refund", run_index=2))
    assert (conv.agent_version, conv.test_id, conv.run_index) == ("v2", "late_refund", 2)
    assert conv.turns[-1].text == "Refunded Rs 1500"
    assert [(call.name, call.args, call.result) for call in conv.turns[-1].tool_calls] == [
        ("check", {"txn_id": "T1"}, "failed"),
        ("refund", {"txn_id": "T1", "amount": 1500}, {"refunded": 1500}),
    ]
    assert conv.turns[-1].tokens == TokenUsage(input=11, output=3)
    assert conv.cost_usd == pytest.approx(0.5)


async def test_rule5_wrapped_async_agent_crash_keeps_what_was_recorded_so_far():
    @agenttrial.tool
    def check(txn_id: str) -> str:
        return "failed"

    @agenttrial.agent(version="v1")
    @passthrough
    async def bot(messages: Messages) -> str:
        check("T1")
        agenttrial.record_usage(input_tokens=10, output_tokens=2, cost_usd=0.5)
        await asyncio.sleep(0)
        raise WrappedError("model timed out")

    conv = await finish(bot.run(hello()))
    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error == "WrappedError: model timed out"
    assert conv.turns[-1].text == ""
    assert [(call.name, call.result) for call in conv.turns[-1].tool_calls] == [("check", "failed")]
    assert conv.turns[-1].tokens == TokenUsage(input=10, output=2)
    assert conv.cost_usd == pytest.approx(0.5)


async def test_rule3_wrapped_async_agent_can_still_be_called_directly():
    error = WrappedError("down")
    reply = {"not": "a string"}  # a direct call has no opinion about the return type
    seen: list[object] = []

    @agenttrial.agent(version="v1")
    @passthrough
    async def bot(messages: Messages) -> object:
        seen.append(messages)
        if not messages:
            raise error
        return reply

    messages = hello()
    assert await bot(messages) is reply
    assert len(seen) == 1
    assert seen[0] is messages
    with pytest.raises(WrappedError) as caught:
        await bot([])
    assert caught.value is error


# Rule 4: latency is the agent's time, not the time spent in a queue


async def test_rule4_sync_agent_latency_excludes_waiting_for_a_free_thread():
    runs = 4
    own_ms: dict[str, float] = {}

    @agenttrial.agent(version="v1")
    def bot(messages: Messages) -> str:
        started = time.perf_counter()
        time.sleep(0.1)
        own_ms[messages[0]["text"]] = (time.perf_counter() - started) * 1000
        return "done"

    # With one worker the last run waits for the three before it, about 300 ms.
    # Leaving the block stops the worker, and the loop only lives for this test.
    with ThreadPoolExecutor(max_workers=1) as executor:
        asyncio.get_running_loop().set_default_executor(executor)
        convs = await asyncio.gather(
            *(finish_ok(bot.run([{"role": "user", "text": str(n)}])) for n in range(runs))
        )

    # Compared with what each agent measured itself, so a slow machine is fine.
    extra_ms: list[float] = []
    for conv in convs:
        latency = conv.turns[-1].latency_ms
        assert latency is not None
        assert latency >= 50
        extra_ms.append(latency - own_ms[conv.turns[0].text])
    assert max(extra_ms) < 150, f"latency includes the queue: {extra_ms}"


# Rule 5: CancelledError from the agent is a crash, from the caller it is not


@pytest.mark.parametrize("shape", ["sync", "async", "wrapped", "child-task"])
async def test_rule5_agent_that_raises_cancelled_error_itself_ends_with_an_error(shape: str):
    @agenttrial.tool
    def check() -> str:
        return "failed"

    def sync_bot(messages: Messages) -> str:
        check()
        raise asyncio.CancelledError("gave up")

    async def async_bot(messages: Messages) -> str:
        await asyncio.sleep(0)
        return sync_bot(messages)

    async def child_task_bot(messages: Messages) -> str:
        # How it happens in practice: the agent cancels its own work, then awaits it.
        check()
        child = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        child.cancel()
        await child
        return "never"

    bots: dict[str, Any] = {
        "sync": sync_bot,
        "async": async_bot,
        "wrapped": passthrough(async_bot),
        "child-task": child_task_bot,
    }
    conv = await finish(loose(agenttrial.agent(version="v1"))(bots[shape]).run(hello()))
    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error is not None
    assert conv.outcome.error.startswith("CancelledError")
    assert conv.turns[-1].text == ""
    assert conv.tool_path == ["check"]


async def test_rule5_cancelling_a_wrapped_async_run_is_not_a_crash():
    started = asyncio.Event()
    agent_saw: list[str] = []

    @agenttrial.agent(version="v1")
    @passthrough
    async def bot(messages: Messages) -> str:
        started.set()
        try:
            # Not forever: on a wrong event loop nothing could ever stop this.
            await asyncio.sleep(TIMEOUT)
        except asyncio.CancelledError:
            agent_saw.append("cancelled")
            raise
        return "never"

    task = asyncio.ensure_future(bot.run(hello()))
    # A run that ends without starting the agent must fail here, not hang.
    task.add_done_callback(lambda _: started.set())
    await asyncio.wait_for(started.wait(), TIMEOUT)
    assert not task.done(), "the run ended before the agent was awaited"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, TIMEOUT)
    assert agent_saw == ["cancelled"]
