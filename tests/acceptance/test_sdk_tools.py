"""Acceptance tests for spec 002, the `tool` decorator: rules 1, 2, 7 and 9.

Test names start with the rule they prove. The API is used as `agenttrial.x`
inside each test, so a missing name fails that test and not the whole file.
"""

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

import agenttrial
from agenttrial import Conversation, ToolCall

SECRET = "sk-test-FAKE-1234567890"
TIMEOUT = 10  # only reached when something is stuck


class ToolError(Exception):
    pass


class Opaque:
    """Not JSON-serializable, with a predictable repr."""

    def __init__(self, label: str) -> None:
        self.label = label

    def __repr__(self) -> str:
        return f"<Opaque {self.label}>"


class BrokenRepr:
    def __repr__(self) -> str:
        raise RuntimeError(f"cannot show {SECRET}")


class BrokenStrError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no message for you")


def loose(value: Any) -> Any:
    """Hide a type from pyright, for calls that are wrong on purpose."""
    return value


async def record(body: Callable[[], Awaitable[object]]) -> list[ToolCall]:
    """Run `body` as an agent and return the recorded tool calls."""

    @agenttrial.agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        await body()
        return "done"

    messages: list[dict[str, Any]] = [{"role": "user", "text": "Hi"}]
    conv = await asyncio.wait_for(bot.run(messages), TIMEOUT)
    # A failed assert inside `body` ends up here, as the run's error.
    assert conv.outcome.error is None, conv.outcome.error
    assert conv.turns[-1].text == "done"
    assert Conversation.from_json(conv.to_json()) == conv
    return conv.turns[-1].tool_calls


# Rule 1: a decorated tool is still the same function


def test_rule1_sync_tool_works_outside_a_run():
    result = {"status": "failed"}

    @agenttrial.tool
    def check(txn_id: str) -> dict[str, str]:
        assert txn_id == "T1"
        return result

    assert check("T1") is result
    assert check(txn_id="T1") is result


async def test_rule1_async_tool_works_outside_a_run():
    result = {"status": "ok"}

    @agenttrial.tool
    async def refund(txn_id: str) -> dict[str, str]:
        await asyncio.sleep(0)
        assert txn_id == "T1"
        return result

    assert inspect.iscoroutinefunction(refund)
    assert await refund("T1") is result


@pytest.mark.parametrize("renamed", [False, True])
def test_rule1_keeps_name_docstring_and_signature(renamed: bool):
    def sync_tool(txn_id: str, /, amount: int = 5, *rest: str, fast: bool = False) -> dict:
        """Sync doc."""
        return {}

    async def async_tool(txn_id: str, **extra: int) -> dict:
        """Async doc."""
        return {}

    for original in (sync_tool, async_tool):
        decorate = loose(agenttrial.tool(name="other") if renamed else agenttrial.tool)
        decorated = decorate(original)
        # name= changes the recorded name only, never the function's own name.
        assert decorated.__name__ == original.__name__
        assert decorated.__doc__ == original.__doc__
        assert inspect.signature(decorated) == inspect.signature(original)


async def test_rule1_exceptions_outside_a_run_are_unchanged():
    error = ToolError("down")

    @agenttrial.tool
    def sync_tool() -> None:
        raise error

    @agenttrial.tool
    async def async_tool() -> None:
        raise error

    with pytest.raises(ToolError) as caught:
        sync_tool()
    assert caught.value is error
    with pytest.raises(ToolError) as caught:
        await async_tool()
    assert caught.value is error


async def test_rule1_calls_outside_a_run_are_not_recorded():
    @agenttrial.tool
    def check(txn_id: str) -> str:
        return txn_id

    async def body() -> None:
        check("inside")

    check("before")
    calls = await record(body)
    check("after")
    assert [call.args for call in calls] == [{"txn_id": "inside"}]


async def test_rule1_return_value_inside_a_run_is_the_original_object():
    results = [{"a": [1]}, Opaque("x")]

    @agenttrial.tool
    def sync_tool(index: int) -> object:
        return results[index]

    @agenttrial.tool
    async def async_tool(index: int) -> object:
        return results[index]

    async def body() -> None:
        for index, expected in enumerate(results):
            assert sync_tool(index) is expected
            assert await async_tool(index) is expected

    assert len(await record(body)) == 4


# Rule 2: every call is recorded


async def test_rule2_records_sync_and_async_calls_in_order():
    @agenttrial.tool
    def check(txn_id: str) -> dict[str, str]:
        return {"status": "failed"}

    @agenttrial.tool
    async def refund(txn_id: str, amount: int) -> dict[str, bool]:
        await asyncio.sleep(0)
        return {"ok": True}

    async def body() -> None:
        check("T1")
        await refund("T1", amount=1500)
        check(txn_id="T2")

    calls = await record(body)
    assert [(call.name, call.args, call.result, call.error) for call in calls] == [
        ("check", {"txn_id": "T1"}, {"status": "failed"}, None),
        ("refund", {"txn_id": "T1", "amount": 1500}, {"ok": True}, None),
        ("check", {"txn_id": "T2"}, {"status": "failed"}, None),
    ]
    assert all(call.latency_ms is not None for call in calls)


async def test_rule2_custom_name_is_recorded():
    @agenttrial.tool(name="refund_v2")
    def sync_tool() -> int:
        return 1

    @agenttrial.tool(name="check.status")
    async def async_tool() -> int:
        return 2

    async def body() -> None:
        assert sync_tool() == 1
        assert await async_tool() == 2

    assert [call.name for call in await record(body)] == ["refund_v2", "check.status"]


def test_rule2_empty_name_is_rejected_when_decorating():
    def sync_tool() -> None: ...

    with pytest.raises(ValueError):
        agenttrial.tool(name="")(sync_tool)


async def test_rule2_defaults_are_not_filled_in():
    @agenttrial.tool
    def search(query: str = "all", limit: int = 10) -> None: ...

    async def body() -> None:
        search()
        search(limit=3)

    assert [call.args for call in await record(body)] == [{}, {"limit": 3}]


async def test_rule2_variable_arguments():
    @agenttrial.tool
    def search(index: str, /, *terms: str, **filters: int) -> None: ...

    async def body() -> None:
        search("docs", "late", "refund", year=2026, page=0)
        search("docs")

    assert [call.args for call in await record(body)] == [
        {"index": "docs", "terms": ["late", "refund"], "year": 2026, "page": 0},
        {"index": "docs"},
    ]


async def test_rule2_parameter_names_do_not_clash_with_the_decorator():
    @agenttrial.tool
    def tricky(name: str, func: str, fn: str, args: str, kwargs: str) -> str:
        return name + func + fn + args + kwargs

    given = {"name": "a", "func": "b", "fn": "c", "args": "d", "kwargs": "e"}

    async def body() -> None:
        assert tricky(**given) == "abcde"

    [call] = await record(body)
    assert (call.name, call.args) == ("tricky", given)


async def test_rule2_args_are_a_snapshot_from_the_start_of_the_call():
    @agenttrial.tool
    def sync_tool(order: dict[str, Any], label: Opaque) -> None:
        order["items"].append("added by tool")
        label.label = "changed"

    @agenttrial.tool
    async def async_tool(order: dict[str, Any], label: Opaque) -> None:
        await asyncio.sleep(0)
        order["items"].append("added by tool")
        label.label = "changed"

    async def body() -> None:
        for call_tool in (sync_tool, async_tool):
            order: dict[str, Any] = {"items": ["book"]}
            pending = call_tool(order, Opaque("new"))
            if pending is not None:
                await pending
            assert order["items"] == ["book", "added by tool"]  # the tool got the real object
            order.clear()

    for call in await record(body):
        assert call.args == {"order": {"items": ["book"]}, "label": "<Opaque new>"}


async def test_rule2_result_is_a_snapshot_from_the_return():
    kept: dict[str, Any] = {"items": ["book"]}

    @agenttrial.tool
    def sync_tool() -> dict[str, Any]:
        return kept

    @agenttrial.tool
    async def async_tool() -> dict[str, Any]:
        return kept

    async def body() -> None:
        sync_tool()["items"].append("pen")
        (await async_tool())["items"].append("cup")

    calls = await record(body)
    kept.clear()
    assert [call.result for call in calls] == [{"items": ["book"]}, {"items": ["book", "pen"]}]


async def test_rule2_tool_error_is_recorded_and_reraised_unchanged():
    error = ToolError("gateway down")

    @agenttrial.tool
    def sync_tool(txn_id: str) -> None:
        raise error

    @agenttrial.tool
    async def async_tool(txn_id: str) -> None:
        await asyncio.sleep(0)
        raise error

    async def body() -> None:
        with pytest.raises(ToolError) as caught:
            sync_tool("T1")
        assert caught.value is error
        with pytest.raises(ToolError) as caught:
            await async_tool("T1")
        assert caught.value is error
        assert error.args == ("gateway down",)

    calls = await record(body)
    assert [call.name for call in calls] == ["sync_tool", "async_tool"]
    for call in calls:
        assert call.error == "ToolError: gateway down"
        assert call.args == {"txn_id": "T1"}
        assert call.result is None
        assert call.latency_ms is not None


async def test_rule2_wrong_arguments_raise_the_normal_type_error_and_are_recorded():
    def sync_tool(txn_id: str) -> None: ...

    async def async_tool(txn_id: str) -> None: ...

    messages: list[str] = []
    for original in (sync_tool, async_tool):
        with pytest.raises(TypeError) as caught:
            loose(original)(wrong=1)
        messages.append(str(caught.value))

    decorated_sync = loose(agenttrial.tool(sync_tool))
    decorated_async = loose(agenttrial.tool(async_tool))

    async def body() -> None:
        with pytest.raises(TypeError) as caught:
            decorated_sync(wrong=1)
        assert str(caught.value) == messages[0]
        with pytest.raises(TypeError) as caught:
            await decorated_async(wrong=1)
        assert str(caught.value) == messages[1]

    calls = await record(body)
    assert [(call.name, call.error) for call in calls] == [
        ("sync_tool", f"TypeError: {messages[0]}"),
        ("async_tool", f"TypeError: {messages[1]}"),
    ]


async def test_rule2_latency_is_in_milliseconds_and_covers_the_whole_call():
    @agenttrial.tool
    def sync_tool() -> None:
        time.sleep(0.05)

    @agenttrial.tool
    async def async_tool() -> None:
        await asyncio.sleep(0.05)

    async def body() -> None:
        sync_tool()
        await async_tool()

    for call in await record(body):
        assert call.latency_ms is not None
        # Very wide on purpose: this only catches 0, seconds and microseconds.
        assert 25 <= call.latency_ms < 10_000


async def test_rule2_gathered_calls_are_kept_in_start_order():
    last_done = asyncio.Event()

    @agenttrial.tool
    async def step(number: int) -> int:
        # The first two calls can only finish after the last one has.
        if number == 3:
            last_done.set()
        else:
            await last_done.wait()
        return number * 10

    async def body() -> None:
        assert await asyncio.gather(step(1), step(2), step(3)) == [10, 20, 30]

    calls = await record(body)
    assert [(call.args, call.result) for call in calls] == [
        ({"number": 1}, 10),
        ({"number": 2}, 20),
        ({"number": 3}, 30),
    ]


async def test_rule2_nested_tools_are_both_recorded_outer_first():
    @agenttrial.tool
    def inner(value: int) -> int:
        return value + 1

    @agenttrial.tool
    async def outer(value: int) -> int:
        return inner(value) * 2

    async def body() -> None:
        assert await outer(1) == 4

    calls = await record(body)
    assert [(call.name, call.result) for call in calls] == [("outer", 4), ("inner", 2)]


async def test_rule2_tool_run_in_a_thread_is_recorded():
    @agenttrial.tool
    def check(txn_id: str) -> str:
        return txn_id.lower()

    async def body() -> None:
        assert await asyncio.to_thread(check, "T1") == "t1"

    [call] = await record(body)
    assert (call.name, call.args, call.result) == ("check", {"txn_id": "T1"}, "t1")


async def test_rule2_cancelled_tool_is_recorded_with_an_error():
    started = asyncio.Event()

    @agenttrial.tool
    async def stuck() -> None:
        started.set()
        await asyncio.Event().wait()

    async def body() -> None:
        # What asyncio.wait_for does when an agent gives a tool a time limit.
        task = asyncio.ensure_future(stuck())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    [call] = await record(body)
    assert call.name == "stuck"
    assert call.error is not None
    assert call.error.startswith("CancelledError")


# Rule 7: recording never breaks the tool


async def test_rule7_unserializable_values_are_stored_as_repr():
    result = {"items": [Opaque("result")], "ok": True}

    @agenttrial.tool
    def convert(client: Opaque, amount: int, **extra: object) -> object:
        return result

    async def body() -> None:
        assert convert(Opaque("client"), 5, trace=Opaque("trace")) is result

    [call] = await record(body)
    # Each argument on its own, but the result as a whole.
    assert call.args == {"client": "<Opaque client>", "amount": 5, "trace": "<Opaque trace>"}
    assert call.result == repr(result)


async def test_rule7_self_referencing_result_is_stored_as_repr():
    loop: list[object] = []
    loop.append(loop)

    @agenttrial.tool
    def get_loop() -> object:
        return loop

    async def body() -> None:
        assert get_loop() is loop

    [call] = await record(body)
    assert call.result == "[[...]]"


async def test_rule7_broken_repr_does_not_break_the_tool():
    broken = BrokenRepr()

    @agenttrial.tool
    def sync_tool(value: object, amount: int) -> object:
        return value

    @agenttrial.tool
    async def async_tool(value: object, amount: int) -> object:
        return value

    async def body() -> None:
        # `is` in an if: a failing assert would try to print the broken repr.
        if sync_tool(broken, 1) is not broken or await async_tool(broken, 2) is not broken:
            raise AssertionError("the tool must return the original object")

    calls = await record(body)
    assert [call.name for call in calls] == ["sync_tool", "async_tool"]
    assert [call.args.get("amount") for call in calls] == [1, 2]
    assert [call.error for call in calls] == [None, None]


async def test_rule7_exception_without_a_readable_message_is_still_reraised():
    error = BrokenStrError()

    @agenttrial.tool
    def explode() -> None:
        raise error

    async def body() -> None:
        caught: Exception | None = None
        try:
            explode()
        except BrokenStrError as exc:
            caught = exc
        if caught is not error:
            raise AssertionError("the original exception must reach the agent")

    [call] = await record(body)
    assert call.error is not None
    assert call.error.startswith("BrokenStrError")


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(None, id="none"),
        pytest.param("", id="empty"),
        pytest.param("₹1500 \x00 🎉", id="unicode"),
        pytest.param("x" * 1_000_000, id="huge-text"),
        pytest.param(2**70, id="huge-int"),
        pytest.param((1, (2, 3)), id="tuple"),
        pytest.param({1: "a", None: "b"}, id="non-text-keys"),
        pytest.param({("a", "b"): 1}, id="tuple-keys"),
        pytest.param([float("nan")], id="nan"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param("\ud800", id="lone-surrogate"),
        pytest.param(b"\xff\x00", id="bytes"),
        pytest.param({1}, id="set"),
    ],
)
async def test_rule7_odd_values_still_give_a_conversation_that_round_trips(value: object):
    @agenttrial.tool
    def echo(value: object) -> object:
        return value

    async def body() -> None:
        assert echo(value) is value

    [call] = await record(body)  # record() checks the JSON round trip
    assert "value" in call.args
    assert call.error is None


# Rule 9: nothing secret in the logs


async def test_rule9_tool_values_never_reach_the_logs(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)

    @agenttrial.tool
    def login(api_key: str, client: object) -> object:
        return {"key": api_key, "client": client}

    @agenttrial.tool
    def fail(api_key: str) -> None:
        raise ToolError(f"bad key {api_key}")

    async def body() -> None:
        login(SECRET, BrokenRepr())  # its repr fails with the secret in the message
        with pytest.raises(ToolError):
            fail(SECRET)
        # Always logged, so an empty log can't make this test pass.
        agenttrial.record_usage(input_tokens=-1)

    assert len(await record(body)) == 2
    records = [entry for entry in caplog.records if entry.name != "asyncio"]
    assert records
    assert SECRET not in caplog.text
    # Also the raw fields: another log handler may print args or extras.
    for entry in records:
        for field in vars(entry).values():
            assert SECRET not in str(field)
