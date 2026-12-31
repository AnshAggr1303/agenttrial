"""Acceptance tests for spec 009, part A: `agenttrial.current_run()`.

An agent only receives messages. This is how it, or a tool, learns which run it is in, e.g.
to seed a simulation. The API is used as `agenttrial.x` inside each test, so a missing name
fails that test and not the whole file.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import agenttrial
from agenttrial import Conversation, TestSuite

TIMEOUT = 20  # only reached when something is stuck

Seen = tuple[str | None, int | None] | None
Messages = list[dict[str, Any]]

HELLO: Messages = [{"role": "user", "text": "Hi"}]


def look() -> Seen:
    """What `current_run` says here, as a plain tuple."""
    info = agenttrial.current_run()
    if info is None:
        return None
    assert isinstance(info, agenttrial.RunInfo)
    return info.test_id, info.run_index


def make_agent(body: Callable[[], object], *, is_async: bool = True, version: str = "v1") -> Any:
    def sync_bot(messages: Messages) -> str:
        body()
        return "done"

    async def async_bot(messages: Messages) -> str:
        body()
        return "done"

    return agenttrial.agent(version=version)(async_bot if is_async else sync_bot)


def assert_ok(conv: Conversation) -> None:
    # A failed assert inside an agent ends up here, as the run's error.
    assert conv.outcome.error is None, conv.outcome.error


both_kinds = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def test_is_public():
    assert {"current_run", "RunInfo"} <= set(agenttrial.__all__)


def test_none_outside_a_run():
    assert look() is None


@both_kinds
async def test_calling_the_agent_directly_is_not_a_run(is_async: bool):
    seen: list[Seen] = []
    reply = make_agent(lambda: seen.append(look()), is_async=is_async)(HELLO)
    if is_async:
        await reply
    assert seen == [None]


@both_kinds
@pytest.mark.parametrize(
    "ids",
    [
        {"test_id": "refund", "run_index": 7},
        {"test_id": "refund", "run_index": 0},
        {"test_id": "refund"},
        {"run_index": 10**12},
        {},
    ],
    ids=["both", "index 0", "only test_id", "only a huge index", "neither"],
)
async def test_agent_sees_the_ids_given_to_run(ids: dict[str, Any], is_async: bool):
    seen: list[Seen] = []
    assert_ok(await make_agent(lambda: seen.append(look()), is_async=is_async).run(HELLO, **ids))
    # Without ids it is still a run: a RunInfo of two Nones, not None.
    assert seen == [(ids.get("test_id"), ids.get("run_index"))]


async def test_is_read_only():
    def body() -> None:
        info: Any = agenttrial.current_run()
        for name, value in (("test_id", "other"), ("run_index", 5)):
            with pytest.raises((AttributeError, TypeError, ValueError)):
                setattr(info, name, value)
        assert look() == ("t", 1)

    assert_ok(await make_agent(body).run(HELLO, test_id="t", run_index=1))


async def test_tools_threads_and_child_tasks_see_it():
    seen: dict[str, Seen] = {}

    @agenttrial.tool
    def sync_tool(where: str) -> None:
        seen[where] = look()

    @agenttrial.tool
    async def async_tool(where: str) -> None:
        await asyncio.sleep(0)
        seen[where] = look()

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        sync_tool("sync tool")
        await async_tool("async tool")
        await asyncio.to_thread(sync_tool, "thread")
        await asyncio.create_task(async_tool("task"))
        async with asyncio.TaskGroup() as group:
            group.create_task(async_tool("task group"))
        return "done"

    assert_ok(await bot.run(HELLO, test_id="t", run_index=3))
    places = ("sync tool", "async tool", "thread", "task", "task group")
    assert seen == dict.fromkeys(places, ("t", 3))


@both_kinds
async def test_concurrent_runs_see_their_own(is_async: bool):
    count = 4  # as many threads as asyncio always has
    seen: dict[str, list[Seen]] = {}
    all_started = asyncio.Barrier(count)
    loop = asyncio.get_running_loop()

    def note(messages: Messages) -> None:
        seen.setdefault(messages[0]["text"], []).append(look())

    @agenttrial.agent(version="v1")
    async def async_bot(messages: Messages) -> str:
        note(messages)
        await all_started.wait()
        note(messages)
        return "done"

    @agenttrial.agent(version="v1")
    def sync_bot(messages: Messages) -> str:
        note(messages)
        asyncio.run_coroutine_threadsafe(all_started.wait(), loop).result(TIMEOUT)
        note(messages)
        return "done"

    bot: Any = async_bot if is_async else sync_bot
    async with asyncio.timeout(TIMEOUT):
        convs = await asyncio.gather(
            *(
                bot.run([{"role": "user", "text": str(i)}], test_id=f"t{i}", run_index=i)
                for i in range(count)
            )
        )
    for conv in convs:
        assert_ok(conv)
    assert seen == {str(i): [(f"t{i}", i)] * 2 for i in range(count)}


async def test_nested_run_sees_its_own_and_the_outer_one_comes_back():
    seen: list[Seen] = []

    def crash() -> None:
        seen.append(look())
        raise RuntimeError("boom")

    @agenttrial.agent(version="outer")
    async def outer(messages: Messages) -> str:
        seen.append(look())
        await make_agent(crash).run(messages, test_id="inner", run_index=2)
        seen.append(look())
        await make_agent(lambda: seen.append(look())).run(messages)
        seen.append(look())
        return "done"

    assert_ok(await outer.run(HELLO, test_id="outer", run_index=1))
    assert seen == [("outer", 1), ("inner", 2), ("outer", 1), (None, None), ("outer", 1)]


@both_kinds
@pytest.mark.parametrize("crashes", [False, True], ids=["ok", "crash"])
async def test_none_again_after_a_run(crashes: bool, is_async: bool):
    seen: list[Seen] = []

    def body() -> None:
        seen.append(look())
        if crashes:
            raise RuntimeError("boom")

    conv = await make_agent(body, is_async=is_async).run(HELLO, test_id="t", run_index=1)
    assert (conv.errored, seen, look()) == (crashes, [("t", 1)], None)


@both_kinds
async def test_run_suite_gives_every_run_its_ids(is_async: bool, tmp_path: Path):
    tests = [{"id": name, "input": "Hi", "runs": 3} for name in ("a", "b")]
    suite = TestSuite.model_validate({"suite": "s", "tests": tests})
    seen: dict[str, list[Seen]] = {"v1": [], "v2": []}

    def make(version: str) -> Any:
        return make_agent(lambda: seen[version].append(look()), is_async=is_async, version=version)

    async with asyncio.timeout(TIMEOUT):
        await agenttrial.run_suite(suite, old=make("v1"), new=make("v2"), runs_dir=tmp_path)
    expected = [(name, i) for name in ("a", "b") for i in range(3)]
    for ids in seen.values():
        assert sorted(ids, key=str) == expected
