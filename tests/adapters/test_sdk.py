import asyncio
import gc
import logging
import threading
import warnings
from typing import Any

import pytest

from agenttrial import Conversation, agent, record_usage, tool


@agent(version="v1")
def echo(messages: list[dict[str, Any]]) -> str:
    return messages[-1]["text"] if messages else "empty"


async def test_self_and_cls_are_not_recorded():
    class Api:
        def __repr__(self) -> str:
            return "Api(key=secret)"

        @tool
        def check(self, txn_id: str) -> str:
            return txn_id

        @classmethod
        @tool
        def build(cls, size: int) -> int:
            return size

    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        Api().check("T1")
        Api.build(2)
        return "done"

    conv = await bot.run([])
    assert [call.args for call in conv.turns[-1].tool_calls] == [{"txn_id": "T1"}, {"size": 2}]


async def test_wrong_arguments_are_recorded_as_far_as_they_can_be():
    @tool
    def check(txn_id: str, amount: int) -> None: ...

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        wrong: Any = check
        with pytest.raises(TypeError):
            wrong("T1", other=2)
        return "done"

    conv = await bot.run([])
    assert conv.turns[-1].tool_calls[0].args == {"txn_id": "T1", "other": 2}


async def test_a_failure_while_binding_only_logs_its_type(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    @tool
    def check(txn_id: str) -> str:
        return txn_id

    def broken(func: object) -> None:
        raise RuntimeError("secret")

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        with monkeypatch.context() as patch:
            patch.setattr("inspect.signature", broken)
            return check("T1")

    with caplog.at_level(logging.WARNING, logger="agenttrial"):
        conv = await bot.run([])
    assert conv.turns[-1].text == "T1"
    assert conv.turns[-1].tool_calls[0].args == {}
    assert "RuntimeError" in caplog.text
    assert "secret" not in caplog.text


async def test_history_with_agent_turns_and_extra_keys():
    seen: list[dict[str, Any]] = []

    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        seen.extend(messages)
        return "done"

    messages = [
        {"role": "user", "text": "Hi", "id": 7},
        {"role": "agent", "text": "Hello"},
        {"role": "user", "text": "Refund"},
    ]
    conv = await bot.run(messages)
    assert seen == messages
    assert [turn.role for turn in conv.turns] == ["user", "agent", "user", "agent"]


async def test_empty_input():
    conv = await echo.run([])
    assert [(turn.role, turn.text) for turn in conv.turns] == [("agent", "empty")]


@pytest.mark.parametrize(
    "options", [{"run_index": -1}, {"run_index": True}, {"run_index": 1.5}, {"test_id": 3}]
)
async def test_invalid_run_values_raise_before_the_agent_is_called(options: dict[str, Any]):
    calls: list[object] = []

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        calls.append(messages)
        return "done"

    with pytest.raises(ValueError):
        await bot.run([], **options)
    assert calls == []


async def test_direct_call_of_an_agent_inside_a_run_belongs_to_the_outer_run():
    @tool
    def check() -> None: ...

    @agent(version="b")
    def inner(messages: list[dict[str, Any]]) -> str:
        check()
        record_usage(input_tokens=1)
        return "inner"

    @agent(version="a")
    async def outer(messages: list[dict[str, Any]]) -> str:
        return inner(messages)

    conv = await outer.run([])
    assert conv.tool_path == ["check"]
    assert conv.total_tokens == 1


async def test_lone_surrogates_are_replaced():
    conv = await echo.run([{"role": "user", "text": "a\ud800"}], test_id="t\udfff")
    assert [turn.text for turn in conv.turns] == ["a\ufffd", "a\ufffd"]
    assert conv.test_id == "t\ufffd"
    assert Conversation.from_json(conv.to_json()) == conv


class Disguised:
    """An object that fails as soon as anything asks what class it is."""

    @property
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride]
        raise RuntimeError("no class")


async def test_a_reply_whose_class_property_raises_is_an_ordinary_wrong_reply():
    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> Any:
        return Disguised()

    @agent(version="v1")
    async def async_bot(messages: list[dict[str, Any]]) -> Any:
        return Disguised()

    for conv in [await bot.run([]), await async_bot.run([])]:
        assert conv.outcome.error == "TypeError: the agent must return a str, not Disguised"


async def test_a_tool_result_whose_class_property_raises_is_returned_unchanged():
    value = Disguised()

    @tool
    def make() -> Disguised:
        return value

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        assert make() is value
        return "done"

    conv = await bot.run([])
    assert conv.outcome.error is None
    assert conv.tool_path == ["make"]


async def test_a_keyword_named_like_a_positional_only_parameter_keeps_both():
    @tool
    def check(name: str, /, **fields: str) -> None: ...

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        check("a", name="b")
        return "done"

    conv = await bot.run([])
    assert conv.turns[-1].tool_calls[0].args == {"name": "a", "**name": "b"}


async def test_a_cancellation_handled_before_the_run_does_not_change_the_outcome():
    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        raise asyncio.CancelledError

    async def clean_up_after_being_cancelled() -> Conversation:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(0)
        assert task.cancelling() == 1
        return await bot.run([])

    conv = await asyncio.create_task(clean_up_after_being_cancelled())
    assert conv.outcome.ended_by == "error"


async def test_cancelling_a_sync_run_raises_cancelled_error():
    release = threading.Event()
    started = threading.Event()

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        started.set()
        release.wait(10)
        return "done"

    task = asyncio.create_task(bot.run([]))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()


@pytest.mark.parametrize("cleanup", ["returns a reply", "raises"])
async def test_a_cancelled_run_raises_whatever_the_agent_does(
    cleanup: str, caplog: pytest.LogCaptureFixture
):
    waiting = asyncio.Event()

    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        waiting.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            if cleanup == "raises":
                raise ValueError("cleanup failed") from None
        return "done"

    task = asyncio.create_task(bot.run([]))
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gc.collect()
    assert "never retrieved" not in caplog.text


async def test_a_repeated_cancel_is_passed_on_to_the_agent():
    waiting = asyncio.Event()
    cleaning = asyncio.Event()
    events: list[str] = []

    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        waiting.set()
        try:
            await asyncio.sleep(10)
        finally:
            cleaning.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                events.append("cancelled again")
                raise
        return "done"

    task = asyncio.create_task(bot.run([]))
    await waiting.wait()
    task.cancel()
    await cleaning.wait()
    task.cancel()
    await asyncio.wait({task}, timeout=5)
    assert task.cancelled()
    assert events == ["cancelled again"]


async def test_a_coroutine_returned_after_the_run_was_cancelled_is_closed():
    started = threading.Event()
    release = threading.Event()

    async def reply() -> str:
        return "done"

    def slow(messages: list[dict[str, Any]]) -> Any:
        started.set()
        release.wait(10)
        return reply()

    bot: Any = agent(version="v1")(slow)
    loop = asyncio.get_running_loop()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        task = asyncio.create_task(bot.run([]))
        while not started.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await loop.shutdown_default_executor()
        gc.collect()
    assert [str(w.message) for w in caught] == []


async def test_cancelling_itself_and_returning_without_awaiting_is_a_reply():
    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        return "done"

    conv = await bot.run([])
    assert conv.outcome.error is None
    assert conv.turns[-1].text == "done"


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("sync", [False, True])
def test_interrupts_reach_the_caller_and_are_not_recorded(error: type[BaseException], sync: bool):
    async def async_bot(messages: list[dict[str, Any]]) -> str:
        raise error

    def sync_bot(messages: list[dict[str, Any]]) -> str:
        raise error

    bot: Any = agent(version="v1")(sync_bot if sync else async_bot)

    async def caller() -> str:
        try:
            await bot.run([])
        except error:
            return "reached the caller"
        return "recorded"

    assert asyncio.run(caller()) == "reached the caller"
