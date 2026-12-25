"""Acceptance tests for spec 002, `agent` and `record_usage`: rules 3 to 9.

Test names start with the rule they prove. The API is used as `agenttrial.x`
inside each test, so a missing name fails that test and not the whole file.
"""

import asyncio
import copy
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

import agenttrial
from agenttrial import Conversation, TokenUsage

SECRET = "sk-test-FAKE-1234567890"
TIMEOUT = 10  # only reached when something is stuck
RUNS = 20

Messages = list[dict[str, Any]]


class AgentError(Exception):
    pass


def loose(value: Any) -> Any:
    """Hide a type from pyright, for calls that are wrong on purpose."""
    return value


def hello() -> Messages:
    return [{"role": "user", "text": "Hi"}]


def make_agent(body: Callable[[], object], *, is_async: bool, reply: object = "done") -> Any:
    """An agent that runs the same body as a sync or an async function."""

    def sync_bot(messages: Messages) -> object:
        body()
        return reply

    async def async_bot(messages: Messages) -> object:
        body()
        return reply

    return loose(agenttrial.agent(version="v1"))(async_bot if is_async else sync_bot)


async def finish(run: Awaitable[Conversation]) -> Conversation:
    """Await a run with a time limit, and check it can be saved and loaded."""
    conv = await asyncio.wait_for(run, TIMEOUT)
    assert isinstance(conv, Conversation)
    assert Conversation.from_json(conv.to_json()) == conv
    return conv


async def finish_ok(run: Awaitable[Conversation]) -> Conversation:
    conv = await finish(run)
    # A failed assert inside an agent ends up here, as the run's error.
    assert conv.outcome.error is None, conv.outcome.error
    assert conv.outcome.ended_by == "agent"
    return conv


both_kinds = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


# End to end: the example in the spec


async def test_e2e_spec_example():
    class PaymentsApi:
        def status(self, txn_id: str) -> dict[str, Any]:
            return {"txn_id": txn_id, "status": "failed", "amount": 1500}

        async def refund(self, txn_id: str, amount: int) -> dict[str, Any]:
            await asyncio.sleep(0)
            return {"refunded": amount}

    payments_api = PaymentsApi()

    @agenttrial.tool
    def check_txn_status(txn_id: str) -> dict[str, Any]:
        return payments_api.status(txn_id)

    @agenttrial.tool
    async def refund(txn_id: str, amount: int) -> dict[str, Any]:
        return await payments_api.refund(txn_id, amount)

    @agenttrial.agent(version="v2-shorter-prompt")
    async def payease_bot(messages: Messages) -> str:
        status = check_txn_status("T1")
        done = await refund("T1", amount=status["amount"])
        agenttrial.record_usage(input_tokens=812, output_tokens=64, cost_usd=0.0031)
        return f"Refunded Rs {done['refunded']}"

    conv = await finish_ok(payease_bot.run([{"role": "user", "text": "My payment failed"}]))

    assert conv.agent_version == "v2-shorter-prompt"
    assert conv.mode == "text"
    assert [(turn.role, turn.text) for turn in conv.turns] == [
        ("user", "My payment failed"),
        ("agent", "Refunded Rs 1500"),
    ]
    assert conv.tool_path == ["check_txn_status", "refund"]
    check_call, refund_call = conv.turns[1].tool_calls
    assert check_call.args == {"txn_id": "T1"}
    assert check_call.result == {"txn_id": "T1", "status": "failed", "amount": 1500}
    assert refund_call.args == {"txn_id": "T1", "amount": 1500}
    assert refund_call.result == {"refunded": 1500}
    assert conv.turns[1].tokens == TokenUsage(input=812, output=64)
    assert conv.turns[1].latency_ms is not None
    assert conv.cost_usd == pytest.approx(0.0031)


@pytest.mark.parametrize("name", ["tool", "agent", "record_usage", "AgentRun"])
def test_exports_are_public(name: str):
    assert name in agenttrial.__all__
    assert hasattr(agenttrial, name)


# Rule 3: the agent decorator


def test_rule3_version_must_not_be_empty():
    def bot(messages: Messages) -> str:
        return "Hi"

    with pytest.raises(ValueError):
        agenttrial.agent(version="")(bot)


@pytest.mark.parametrize("mistake", ["no version", "none", "no parentheses"])
def test_rule3_version_is_required(mistake: str):
    def bot(messages: Messages) -> str:
        return "Hi"

    agent = loose(agenttrial.agent)
    with pytest.raises((TypeError, ValueError)):
        if mistake == "no version":
            agent()(bot)
        elif mistake == "none":
            agent(version=None)(bot)
        else:
            agent(bot)


@both_kinds
def test_rule3_returns_an_agent_run_that_keeps_name_docstring_and_version(is_async: bool):
    def sync_bot(messages: Messages) -> str:
        """Helps customers."""
        return "Hi"

    async def async_bot(messages: Messages) -> str:
        """Helps customers."""
        return "Hi"

    original = async_bot if is_async else sync_bot
    bot = loose(agenttrial.agent(version="v7"))(original)
    assert isinstance(bot, agenttrial.AgentRun)
    assert bot.version == "v7"
    assert loose(bot).__name__ == original.__name__
    assert bot.__doc__ == "Helps customers."


@both_kinds
async def test_rule3_direct_call_behaves_like_the_original(is_async: bool):
    seen: list[object] = []
    reply = {"not": "a string"}  # a direct call has no opinion about the return type

    def sync_bot(messages: Messages) -> object:
        seen.append(messages)
        return reply

    async def async_bot(messages: Messages) -> object:
        seen.append(messages)
        return reply

    bot = loose(agenttrial.agent(version="v1"))(async_bot if is_async else sync_bot)
    messages = hello()
    returned = bot(messages)
    if is_async:
        returned = await returned
    assert returned is reply
    assert len(seen) == 1
    assert seen[0] is messages


@both_kinds
async def test_rule3_direct_call_raises_the_original_exception(is_async: bool):
    error = AgentError("down")

    def body() -> None:
        raise error

    bot = make_agent(body, is_async=is_async)
    with pytest.raises(AgentError) as caught:
        pending = bot(hello())
        if is_async:
            await pending
    assert caught.value is error


async def test_rule3_direct_calls_are_not_recorded():
    count = 0

    @agenttrial.tool
    def check(number: int) -> None: ...

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        nonlocal count
        count += 1
        check(count)
        agenttrial.record_usage(input_tokens=count, output_tokens=0)
        return "done"

    direct = loose(bot)
    await direct(hello())
    conv = await finish_ok(bot.run(hello()))
    await direct(hello())
    assert count == 3
    assert [call.args for call in conv.turns[-1].tool_calls] == [{"number": 2}]
    assert conv.turns[-1].tokens == TokenUsage(input=2, output=0)


# Rule 4: .run returns a valid Conversation


@both_kinds
async def test_rule4_run_returns_input_turns_then_one_agent_turn(is_async: bool):
    @agenttrial.tool
    def check(txn_id: str) -> str:
        return "failed"

    def body() -> None:
        check("T1")
        check("T2")

    messages: Messages = [
        {"role": "system", "text": "Be kind"},
        {"role": "user", "text": "Hi"},
        {"role": "user", "text": "₹1500 is missing"},
    ]
    bot = make_agent(body, is_async=is_async, reply="On it")
    conv = await finish_ok(bot.run(messages, test_id="late_refund", run_index=4))

    assert [(turn.role, turn.text) for turn in conv.turns] == [
        ("system", "Be kind"),
        ("user", "Hi"),
        ("user", "₹1500 is missing"),
        ("agent", "On it"),
    ]
    assert [call.args for call in conv.turns[-1].tool_calls] == [{"txn_id": "T1"}, {"txn_id": "T2"}]
    assert conv.agent_version == "v1"
    assert conv.test_id == "late_refund"
    assert conv.run_index == 4


async def test_rule4_optional_values_default_to_none():
    bot = make_agent(lambda: None, is_async=True)
    conv = await finish_ok(bot.run(hello()))
    assert conv.test_id is None
    assert conv.run_index is None
    assert conv.turns[-1].tool_calls == []
    assert conv.turns[-1].tokens is None
    assert conv.cost_usd is None


async def test_rule4_run_index_zero_is_kept():
    bot = make_agent(lambda: None, is_async=True)
    conv = await finish_ok(bot.run(hello(), run_index=0))
    assert conv.run_index == 0


@pytest.mark.parametrize("reply", ["", "x" * 1_000_000], ids=["empty", "huge"])
async def test_rule4_any_text_is_a_valid_reply(reply: str):
    conv = await finish_ok(make_agent(lambda: None, is_async=True, reply=reply).run(hello()))
    assert conv.turns[-1].text == reply


@both_kinds
async def test_rule4_latency_is_in_milliseconds_and_covers_the_agent(is_async: bool):
    conv = await finish_ok(make_agent(lambda: time.sleep(0.05), is_async=is_async).run(hello()))
    latency = conv.turns[-1].latency_ms
    assert latency is not None
    # Very wide on purpose: this only catches 0, seconds and microseconds.
    assert 25 <= latency < 10_000


async def test_rule4_every_run_gets_its_own_id():
    bot = make_agent(lambda: None, is_async=True)
    convs = await asyncio.gather(*(finish_ok(bot.run(hello(), test_id="t")) for _ in range(RUNS)))
    ids = {conv.id for conv in convs}
    assert len(ids) == RUNS
    assert all(ids)


@both_kinds
async def test_rule4_agent_gets_its_own_copy_of_the_messages(is_async: bool):
    messages: Messages = [{"role": "system", "text": "Be kind"}, {"role": "user", "text": "Hi"}]
    before = copy.deepcopy(messages)
    received: list[Messages] = []

    def change(given: Messages) -> str:
        received.append(copy.deepcopy(given))
        given[0]["text"] = "changed"
        given.append({"role": "user", "text": "extra"})
        return "done"

    async def async_change(given: Messages) -> str:
        return change(given)

    bot = loose(agenttrial.agent(version="v1"))(async_change if is_async else change)
    conv = await finish_ok(bot.run(messages))
    assert received == [before]
    assert messages == before
    assert [(turn.role, turn.text) for turn in conv.turns[:-1]] == [
        ("system", "Be kind"),
        ("user", "Hi"),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"role": "robot", "text": "Hi"}, id="unknown-role"),
        pytest.param({"text": "Hi"}, id="no-role"),
        pytest.param({"role": "user"}, id="no-text"),
        pytest.param({"role": "user", "text": 5}, id="text-is-a-number"),
    ],
)
@both_kinds
async def test_rule4_invalid_messages_raise_and_the_agent_is_not_called(
    is_async: bool, bad: dict[str, Any]
):
    called: list[bool] = []
    bot = make_agent(lambda: called.append(True), is_async=is_async)
    with pytest.raises(ValueError):
        await bot.run([*hello(), bad])
    assert called == []


async def test_rule4_sync_agent_does_not_block_the_event_loop():
    released = threading.Event()

    def body() -> None:
        # Only the event loop can set this, so a blocked loop fails here.
        assert released.wait(TIMEOUT / 2), "the event loop was blocked"

    async def release() -> None:
        released.set()

    bot = make_agent(body, is_async=False)
    conv, _ = await asyncio.gather(bot.run(hello()), release())
    assert conv.outcome.error is None, conv.outcome.error


async def test_rule4_sync_agent_can_use_asyncio_run():
    @agenttrial.tool
    async def refund(txn_id: str) -> str:
        await asyncio.sleep(0)
        return "ok"

    async def refund_both() -> list[str]:
        return list(await asyncio.gather(refund("T1"), refund("T2")))

    def body() -> None:
        assert asyncio.run(refund_both()) == ["ok", "ok"]
        agenttrial.record_usage(input_tokens=3, output_tokens=4)

    conv = await finish_ok(make_agent(body, is_async=False).run(hello()))
    assert [call.args for call in conv.turns[-1].tool_calls] == [{"txn_id": "T1"}, {"txn_id": "T2"}]
    assert conv.turns[-1].tokens == TokenUsage(input=3, output=4)


# Rule 5: a crash becomes part of the Conversation


@both_kinds
async def test_rule5_crash_keeps_what_was_recorded_so_far(is_async: bool):
    @agenttrial.tool
    def check(txn_id: str) -> str:
        return "failed"

    def body() -> None:
        check("T1")
        agenttrial.record_usage(input_tokens=10, output_tokens=2, cost_usd=0.5)
        raise AgentError("model timed out")

    bot = make_agent(body, is_async=is_async)
    conv = await finish(bot.run(hello(), test_id="late_refund", run_index=1))

    assert conv.errored
    assert conv.outcome.error == "AgentError: model timed out"
    assert [(turn.role, turn.text) for turn in conv.turns] == [("user", "Hi"), ("agent", "")]
    [call] = conv.turns[-1].tool_calls
    assert (call.name, call.result, call.error) == ("check", "failed", None)
    assert conv.turns[-1].tokens == TokenUsage(input=10, output=2)
    assert conv.turns[-1].latency_ms is not None
    assert conv.cost_usd == pytest.approx(0.5)
    assert (conv.agent_version, conv.test_id, conv.run_index) == ("v1", "late_refund", 1)


async def test_rule5_uncaught_tool_error_ends_the_run():
    @agenttrial.tool
    def check() -> None:
        raise AgentError("gateway down")

    conv = await finish(make_agent(check, is_async=True).run(hello()))
    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error == "AgentError: gateway down"
    assert [call.error for call in conv.turns[-1].tool_calls] == ["AgentError: gateway down"]


async def test_rule5_caught_tool_error_is_not_a_crash():
    @agenttrial.tool
    def check() -> None:
        raise AgentError("gateway down")

    def body() -> None:
        with pytest.raises(AgentError):
            check()

    conv = await finish_ok(make_agent(body, is_async=True).run(hello()))
    assert [call.error for call in conv.turns[-1].tool_calls] == ["AgentError: gateway down"]


async def test_rule5_exception_without_a_message():
    def body() -> None:
        raise AgentError

    conv = await finish(make_agent(body, is_async=True).run(hello()))
    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error is not None
    assert conv.outcome.error.startswith("AgentError")


async def test_rule5_stop_iteration_from_a_sync_agent():
    # asyncio futures refuse StopIteration, so passing it out of a thread is a trap.
    def body() -> None:
        raise StopIteration("no more items")

    conv = await finish(make_agent(body, is_async=False).run(hello()))
    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error == "StopIteration: no more items"


@pytest.mark.parametrize("reply", [None, 5, b"Hi", {"text": "Hi"}], ids=repr)
@both_kinds
async def test_rule5_reply_that_is_not_text_is_a_type_error(is_async: bool, reply: object):
    @agenttrial.tool
    def check() -> None: ...

    conv = await finish(make_agent(check, is_async=is_async, reply=reply).run(hello()))
    assert conv.outcome.ended_by == "error"
    assert conv.outcome.error is not None
    assert conv.outcome.error.startswith("TypeError: ")
    assert conv.turns[-1].role == "agent"
    assert conv.turns[-1].text == ""
    assert conv.tool_path == ["check"]


async def test_rule5_cancelling_an_async_run_is_not_a_crash():
    started = asyncio.Event()

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        started.set()
        await asyncio.Event().wait()
        return "never"

    task = asyncio.ensure_future(bot.run(hello()))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, TIMEOUT)


async def test_rule5_cancelling_a_sync_run_is_not_a_crash():
    started = threading.Event()
    release = threading.Event()

    def body() -> None:
        started.set()
        release.wait(TIMEOUT)

    task = asyncio.ensure_future(make_agent(body, is_async=False).run(hello()))
    try:
        assert await asyncio.to_thread(started.wait, TIMEOUT)
        task.cancel()
        # Python can't stop the thread, but the caller must not have to wait for it.
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, TIMEOUT / 2)
    finally:
        release.set()


# Rule 6: record_usage


@both_kinds
async def test_rule6_usage_is_summed(is_async: bool):
    def body() -> None:
        agenttrial.record_usage(input_tokens=100, output_tokens=10, cost_usd=0.25)
        agenttrial.record_usage(input_tokens=10**12, output_tokens=5, cost_usd=0.5)
        agenttrial.record_usage(input_tokens=1)

    conv = await finish_ok(make_agent(body, is_async=is_async).run(hello()))
    assert conv.turns[-1].tokens == TokenUsage(input=10**12 + 101, output=15)
    assert conv.cost_usd == pytest.approx(0.75)


@pytest.mark.parametrize(
    "usage,tokens,cost",
    [
        pytest.param({}, None, None, id="nothing"),
        pytest.param({"cost_usd": 0.5}, None, 0.5, id="only-cost"),
        pytest.param({"input_tokens": 5}, TokenUsage(input=5, output=0), None, id="only-input"),
        pytest.param({"output_tokens": 5}, TokenUsage(input=0, output=5), None, id="only-output"),
        pytest.param(
            {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0},
            TokenUsage(input=0, output=0),
            0,
            id="zero-is-reported",
        ),
    ],
)
async def test_rule6_every_argument_is_optional(
    usage: dict[str, Any], tokens: TokenUsage | None, cost: float | None
):
    bot = make_agent(lambda: agenttrial.record_usage(**usage), is_async=True)
    conv = await finish_ok(bot.run(hello()))
    assert conv.turns[-1].tokens == tokens
    assert conv.cost_usd == cost


async def test_rule6_usage_from_tools_and_tasks_counts():
    @agenttrial.tool
    async def summarize() -> None:
        await asyncio.sleep(0)
        agenttrial.record_usage(input_tokens=10, output_tokens=1, cost_usd=0.25)

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        await asyncio.gather(summarize(), summarize(), summarize())
        return "done"

    conv = await finish_ok(bot.run(hello()))
    assert conv.turns[-1].tokens == TokenUsage(input=30, output=3)
    assert conv.cost_usd == pytest.approx(0.75)


async def test_rule6_outside_a_run_does_nothing():
    def body() -> None:
        agenttrial.record_usage(input_tokens=1, output_tokens=1, cost_usd=0.5)

    agenttrial.record_usage(input_tokens=1000, output_tokens=1000, cost_usd=1000)
    conv = await finish_ok(make_agent(body, is_async=True).run(hello()))
    agenttrial.record_usage(input_tokens=1000, output_tokens=1000, cost_usd=1000)
    assert conv.turns[-1].tokens == TokenUsage(input=1, output=1)
    assert conv.cost_usd == pytest.approx(0.5)


# Rule 7: recording never breaks the agent


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"input_tokens": -1}, id="negative-input"),
        pytest.param({"output_tokens": -1}, id="negative-output"),
        pytest.param({"cost_usd": -0.01}, id="negative-cost"),
        pytest.param({"input_tokens": "lots"}, id="tokens-are-text"),
        pytest.param({"cost_usd": "free"}, id="cost-is-text"),
        pytest.param({"cost_usd": float("nan")}, id="cost-is-nan"),
        pytest.param({"cost_usd": float("inf")}, id="cost-is-infinite"),
    ],
)
async def test_rule7_invalid_usage_is_logged_and_ignored(
    bad: dict[str, Any], caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)

    def only_bad() -> None:
        agenttrial.record_usage(**bad)

    def bad_then_good() -> None:
        agenttrial.record_usage(**bad)
        agenttrial.record_usage(input_tokens=7, output_tokens=3, cost_usd=0.5)

    conv = await finish_ok(make_agent(only_bad, is_async=True).run(hello()))
    assert conv.turns[-1].tokens is None
    assert conv.cost_usd is None
    assert [entry for entry in caplog.records if entry.name != "asyncio"]

    conv = await finish_ok(make_agent(bad_then_good, is_async=True).run(hello()))
    assert conv.turns[-1].tokens == TokenUsage(input=7, output=3)
    assert conv.cost_usd == pytest.approx(0.5)


@both_kinds
async def test_rule7_unserializable_tool_result_does_not_break_the_run(is_async: bool):
    class BrokenRepr:
        def __repr__(self) -> str:
            raise RuntimeError("no repr")

    @agenttrial.tool
    def connect(broken: bool) -> object:
        return BrokenRepr() if broken else {1}

    def body() -> None:
        connect(True)
        connect(False)

    conv = await finish_ok(make_agent(body, is_async=is_async).run(hello()))
    assert conv.tool_path == ["connect", "connect"]
    assert conv.turns[-1].text == "done"
    assert conv.turns[-1].tool_calls[1].result == "{1}"


# Rule 8: concurrent runs stay apart


def check_runs_are_separate(convs: list[Conversation]) -> None:
    assert len(convs) == RUNS
    for number, conv in enumerate(convs):
        assert conv.outcome.error is None, conv.outcome.error
        assert conv.run_index == number
        assert conv.turns[0].text == str(number)
        assert conv.turns[-1].text == f"reply {number}"
        assert [(call.name, call.args, call.result) for call in conv.turns[-1].tool_calls] == [
            ("first", {"run": number}, f"first {number}"),
            ("second", {"run": number}, f"second {number}"),
            ("first", {"run": number}, f"first {number}"),
        ]
        assert conv.turns[-1].tokens == TokenUsage(input=number, output=1)


async def test_rule8_20_concurrent_async_runs():
    # Every call waits until all 20 runs are inside the same call.
    everyone = asyncio.Barrier(RUNS)

    @agenttrial.tool
    async def first(run: int) -> str:
        await everyone.wait()
        return f"first {run}"

    @agenttrial.tool
    async def second(run: int) -> str:
        await everyone.wait()
        return f"second {run}"

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        number = int(messages[0]["text"])
        await first(number)
        await second(number)
        agenttrial.record_usage(input_tokens=number, output_tokens=1)
        await first(number)
        return f"reply {number}"

    runs = (bot.run([{"role": "user", "text": str(n)}], run_index=n) for n in range(RUNS))
    check_runs_are_separate(await asyncio.wait_for(asyncio.gather(*runs), TIMEOUT))


async def test_rule8_20_concurrent_sync_runs():
    # Two runs at a time meet inside a tool. Not all 20: a small CI machine may
    # have only 5 worker threads. One barrier per step means at most one run is
    # ever left waiting at each, so 5 threads are always enough.
    meet_first = threading.Barrier(2, timeout=TIMEOUT / 2)
    meet_second = threading.Barrier(2, timeout=TIMEOUT / 2)

    @agenttrial.tool
    def first(run: int) -> str:
        return f"first {run}"

    @agenttrial.tool
    def second(run: int) -> str:
        meet_second.wait()
        return f"second {run}"

    @agenttrial.agent(version="v1")
    def bot(messages: Messages) -> str:
        number = int(messages[0]["text"])
        first(number)
        meet_first.wait()
        second(number)
        agenttrial.record_usage(input_tokens=number, output_tokens=1)
        first(number)
        return f"reply {number}"

    runs = (bot.run([{"role": "user", "text": str(n)}], run_index=n) for n in range(RUNS))
    check_runs_are_separate(await asyncio.wait_for(asyncio.gather(*runs), TIMEOUT))


async def test_rule8_a_run_inside_a_run_keeps_its_own_calls():
    @agenttrial.tool
    def note(where: str) -> None: ...

    inner_convs: list[Conversation] = []

    @agenttrial.agent(version="inner")
    async def inner(messages: Messages) -> str:
        note("inner")
        agenttrial.record_usage(input_tokens=100, output_tokens=100)
        return "inner done"

    @agenttrial.agent(version="outer")
    async def outer(messages: Messages) -> str:
        note("before")
        inner_convs.append(await inner.run(messages))
        note("after")
        agenttrial.record_usage(input_tokens=1, output_tokens=1)
        return "outer done"

    conv = await finish_ok(outer.run(hello()))
    [inner_conv] = inner_convs
    assert [call.args["where"] for call in conv.turns[-1].tool_calls] == ["before", "after"]
    assert [call.args["where"] for call in inner_conv.turns[-1].tool_calls] == ["inner"]
    assert conv.turns[-1].tokens == TokenUsage(input=1, output=1)
    assert inner_conv.turns[-1].tokens == TokenUsage(input=100, output=100)


async def test_rule8_a_crashed_run_does_not_affect_the_next_one():
    @agenttrial.tool
    def note(where: str) -> None: ...

    def crash() -> None:
        note("crash")
        raise AgentError("down")

    crashed = await finish(make_agent(crash, is_async=True).run(hello()))
    note("outside")
    conv = await finish_ok(make_agent(lambda: note("next"), is_async=True).run(hello()))
    assert [call.args for call in crashed.turns[-1].tool_calls] == [{"where": "crash"}]
    assert [call.args for call in conv.turns[-1].tool_calls] == [{"where": "next"}]


# Rule 9: nothing secret in the logs


@both_kinds
async def test_rule9_messages_replies_and_errors_never_reach_the_logs(
    is_async: bool, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)

    def body() -> None:
        # Always logged, so an empty log can't make this test pass.
        agenttrial.record_usage(input_tokens=-1)

    def crash() -> None:
        body()
        raise AgentError(f"bad key {SECRET}")

    messages: Messages = [{"role": "user", "text": f"my key is {SECRET}"}]
    await finish_ok(make_agent(body, is_async=is_async, reply=f"got {SECRET}").run(messages))
    crashed = await finish(make_agent(crash, is_async=is_async).run(messages))
    assert crashed.outcome.error == f"AgentError: bad key {SECRET}"  # recorded, just not logged

    # A reply of the wrong type and an invalid message are also not worth leaking.
    await finish(make_agent(body, is_async=is_async, reply={"key": SECRET}).run(messages))
    with pytest.raises(ValueError):
        await make_agent(body, is_async=is_async).run([{"role": SECRET, "text": SECRET}])

    records = [entry for entry in caplog.records if entry.name != "asyncio"]
    assert records
    assert SECRET not in caplog.text
    # Also the raw fields: another log handler may print args or extras.
    for entry in records:
        for field in vars(entry).values():
            assert SECRET not in str(field)
