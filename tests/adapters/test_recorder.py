import asyncio
import logging
import threading
from decimal import Decimal
from typing import Any

import pytest

from agenttrial.adapters.recorder import (
    Recorder,
    clean_text,
    current,
    describe_error,
    recording,
)
from agenttrial.format import Conversation, Outcome, TokenUsage, ToolCall, Turn

SECRET = "sk-test-FAKE-1234567890"


class BrokenRepr:
    def __repr__(self) -> str:
        raise RuntimeError(SECRET)


class BrokenStr(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no")


class BrokenMapping(dict[str, Any]):
    def items(self) -> Any:
        raise RuntimeError(SECRET)


def nested(levels: int) -> list[Any]:
    value: list[Any] = []
    for _ in range(levels - 1):
        value = [value]
    return value


def round_trip(calls: list[ToolCall]) -> None:
    conv = Conversation(
        id="c",
        agent_version="v1",
        turns=[Turn(role="agent", tool_calls=calls)],
        outcome=Outcome(ended_by="agent"),
    )
    assert Conversation.from_json(conv.to_json()) == conv


def recorded(value: Any) -> Any:
    """Record `value` as argument and result, and return what was stored."""
    recorder = Recorder()
    recorder.start_call("t", {"v": value}).finish(value)
    [call] = recorder.tool_calls()
    round_trip([call])
    assert call.args["v"] == call.result
    return call.result


def test_current_is_set_only_while_recording_and_nests():
    assert current() is None
    with recording() as outer:
        assert current() is outer
        with recording() as inner:
            assert inner is not outer
            assert current() is inner
        assert current() is outer
    assert current() is None


def test_previous_recorder_is_restored_after_an_error():
    with pytest.raises(KeyError), recording():
        raise KeyError
    assert current() is None


async def test_concurrent_tasks_have_their_own_recorder():
    both = asyncio.Barrier(2)

    async def run(name: str) -> list[str]:
        with recording() as recorder:
            await both.wait()
            active = current()
            assert active is not None
            active.start_call(name, {})
            return [call.name for call in recorder.tool_calls()]

    assert await asyncio.gather(run("a"), run("b")) == [["a"], ["b"]]


def test_calls_are_in_start_order_with_outcomes():
    recorder = Recorder()
    first = recorder.start_call("first", {"a": 1})
    second = recorder.start_call("second", {})
    recorder.start_call("never_finished", {})
    second.fail(ValueError("bad"))
    first.finish("ok")
    calls = recorder.tool_calls()
    assert [(c.name, c.args, c.result, c.error) for c in calls] == [
        ("first", {"a": 1}, "ok", None),
        ("second", {}, None, "ValueError: bad"),
        ("never_finished", {}, None, None),
    ]
    assert [c.latency_ms is None for c in calls] == [False, False, True]
    round_trip(calls)


def test_latency_is_in_milliseconds(monkeypatch: pytest.MonkeyPatch):
    clock = iter([10.0, 10.25])
    monkeypatch.setattr("time.perf_counter", lambda: next(clock))
    recorder = Recorder()
    recorder.start_call("t", {}).finish(None)
    assert recorder.tool_calls()[0].latency_ms == 250


def test_later_activity_does_not_change_returned_calls():
    recorder = Recorder()
    handle = recorder.start_call("t", {})
    before = recorder.tool_calls()
    handle.finish("late")
    recorder.start_call("other", {})
    assert len(before) == 1
    assert before[0].result is None


def test_snapshots_are_detached_from_the_live_objects():
    args = {"items": ["a"]}
    result = {"items": ["b"]}
    recorder = Recorder()
    handle = recorder.start_call("t", args)
    args["items"].append("changed")
    handle.finish(result)
    result["items"].append("changed")
    [call] = recorder.tool_calls()
    assert (call.args, call.result) == ({"items": ["a"]}, {"items": ["b"]})


@pytest.mark.parametrize(
    "value,stored",
    [
        (None, None),
        ((1, (2,)), [1, [2]]),
        ({1: "a", None: "b"}, {"1": "a", "null": "b"}),
        ("a\ud800b", "a\ufffdb"),
        ({"\udfff": ["\ud800"]}, {"\ufffd": ["\ufffd"]}),
        ("\\ud800 is only text", "\\ud800 is only text"),
        (2**70, 2**70),
        (10**4299, 10**4299),
        (1e308, 1e308),
        (nested(100), nested(100)),
    ],
)
def test_json_values_are_stored_as_json_data(value: object, stored: object):
    assert recorded(value) == stored


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        [float("-inf")],
        b"x",
        {1},
        {("a", "b"): 1},
        {1: "a", "1": "b"},
        {chr(0xD800): 1, chr(0xD801): 2},
        nested(101),
        nested(500),
    ],
)
def test_other_values_are_stored_as_repr(value: object):
    assert recorded(value) == clean_text(repr(value))


def test_self_reference_is_stored_as_repr():
    loop: list[object] = []
    loop.append(loop)
    assert recorded(loop) == "[[...]]"


@pytest.mark.parametrize(
    "value,kind",
    [(BrokenRepr(), "BrokenRepr"), (nested(100_000), "list"), (10**5000, "int")],
    ids=["broken-repr", "very-deep", "too-many-digits"],
)
def test_values_without_a_repr_get_a_placeholder(value: object, kind: str):
    assert recorded(value) == f"<unrepresentable {kind}>"


def test_each_argument_is_snapshotted_on_its_own():
    recorder = Recorder()
    recorder.start_call("t", {"bad": {1}, "good": [1]})
    assert recorder.tool_calls()[0].args == {"bad": "{1}", "good": [1]}


@pytest.mark.parametrize("name,args", [("", {}), (None, {}), ("t", BrokenMapping()), ("t", None)])
def test_a_call_is_kept_whatever_it_is_given(name: Any, args: Any):
    recorder = Recorder()
    recorder.start_call(name, args).finish(1)
    [call] = recorder.tool_calls()
    assert call.result == 1
    assert call.args == {}
    round_trip([call])


@pytest.mark.parametrize(
    "exc,described",
    [
        (ValueError("bad"), "ValueError: bad"),
        (KeyError(), "KeyError: "),
        (BrokenStr(), "BrokenStr: <unreadable message>"),
        (ValueError("\ud800"), "ValueError: \ufffd"),
    ],
)
def test_describe_error(exc: BaseException, described: str):
    assert describe_error(exc) == described


def test_usage_starts_as_not_reported():
    recorder = Recorder()
    recorder.add_usage()
    assert recorder.tokens() is None
    assert recorder.cost_usd() is None


def test_usage_is_summed_and_a_missing_kind_counts_as_zero():
    recorder = Recorder()
    recorder.add_usage(input_tokens=5)
    assert recorder.tokens() == TokenUsage(input=5, output=0)
    recorder.add_usage(input_tokens=1, output_tokens=2, cost_usd=0.25)
    recorder.add_usage(cost_usd=Decimal("0.5"))  # type: ignore[arg-type]
    assert recorder.tokens() == TokenUsage(input=6, output=2)
    assert recorder.cost_usd() == 0.75


@pytest.mark.parametrize(
    "bad",
    [
        {"input_tokens": -1},
        {"input_tokens": True},
        {"output_tokens": 1.5},
        {"output_tokens": "1"},
        {"cost_usd": -0.1},
        {"cost_usd": True},
        {"cost_usd": "1"},
        {"cost_usd": float("nan")},
        {"cost_usd": float("inf")},
        {"cost_usd": 10**400},
    ],
)
def test_one_invalid_value_drops_the_whole_report(
    bad: dict[str, Any], caplog: pytest.LogCaptureFixture
):
    recorder = Recorder()
    report: dict[str, Any] = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 1.0, **bad}
    recorder.add_usage(**report)
    assert recorder.tokens() is None
    assert recorder.cost_usd() is None
    assert [(r.name, r.levelno) for r in caplog.records] == [("agenttrial", logging.WARNING)]


def test_cost_that_overflows_is_not_reported():
    recorder = Recorder()
    recorder.add_usage(cost_usd=1e308)
    recorder.add_usage(cost_usd=1e308)
    assert recorder.cost_usd() is None


def test_nothing_is_lost_across_threads():
    threads, each = 8, 200
    start = threading.Barrier(threads, timeout=5)

    def work(recorder: Recorder) -> None:
        start.wait()
        for i in range(each):
            recorder.start_call("t", {"i": i}).finish(i)
            recorder.add_usage(input_tokens=1, output_tokens=2, cost_usd=1)

    recorder = Recorder()
    workers = [threading.Thread(target=work, args=(recorder,)) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    total = threads * each
    assert len(recorder.tool_calls()) == total
    assert recorder.tokens() == TokenUsage(input=total, output=2 * total)
    assert recorder.cost_usd() == total


async def test_to_thread_records_into_the_same_run():
    def work() -> None:
        recorder = current()
        assert recorder is not None
        recorder.start_call("in_thread", {})

    with recording() as recorder:
        await asyncio.to_thread(work)
    assert [call.name for call in recorder.tool_calls()] == ["in_thread"]


def test_logs_never_contain_values(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)
    recorder = Recorder()
    recorder.start_call("t", {SECRET: BrokenRepr()}).finish(BrokenRepr())
    recorder.start_call("t", BrokenMapping()).fail(ValueError(SECRET))
    recorder.add_usage(input_tokens=SECRET)  # type: ignore[arg-type]
    assert caplog.records
    assert SECRET not in caplog.text
    for record in caplog.records:
        assert record.exc_info is None
        assert all(SECRET not in str(field) for field in vars(record).values())
