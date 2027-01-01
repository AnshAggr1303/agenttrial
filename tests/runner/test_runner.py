"""What the acceptance tests of `run_suite` leave out."""

import asyncio
import gc
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import agenttrial
from agenttrial import AgentRunError, TestSuite, agent, record_usage, run_suite
from agenttrial.runner import load_results
from agenttrial.runner.runner import Version, run_versions

Messages = list[dict[str, Any]]


def suite(runs: int = 1) -> TestSuite:
    return TestSuite.model_validate(
        {"suite": "s", "tests": [{"id": "t", "input": "hi", "runs": runs}]}
    )


@agent(version="v1")
async def old(messages: Messages) -> str:
    return "ok"


@agent(version="v2")
def new(messages: Messages) -> str:
    return "ok"


def own_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("agenttrial-run")]


async def test_a_second_cancel_stops_waiting_for_the_clean_up(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    running, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @agent(version="slow")
    async def slow(messages: Messages) -> str:
        running.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            raise RuntimeError("clean-up failed")

    async def caller() -> None:
        results = await run_suite(suite(), old=slow, new=new, concurrency=1, runs_dir=tmp_path)
        task = asyncio.current_task()
        assert task is not None and task.cancelling() == 0
        assert results.stopped_reason == "cancelled"
        assert load_results(tmp_path / results.run_id) == results

    task = asyncio.create_task(caller())
    await running.wait()
    task.cancel()
    await cleaning.wait()
    task.cancel()
    await asyncio.wait_for(task, 2)  # well before the 5 s of clean-up are over

    release.set()
    await asyncio.sleep(0.05)
    gc.collect()
    assert "never retrieved" not in caplog.text


async def test_a_cancel_after_the_last_run_leaves_the_suite_complete(tmp_path: Path):
    async def caller() -> agenttrial.RunResults:
        task = asyncio.current_task()
        assert task is not None

        def on_progress(done: int, total: int) -> None:
            if done == total:
                task.cancel()

        results = await run_suite(
            suite(), old=old, new=new, on_progress=on_progress, runs_dir=tmp_path
        )
        assert task.cancelling() == 0
        await asyncio.sleep(0)
        return results

    results = await asyncio.create_task(caller())

    assert results.stopped_reason is None
    assert len(results.tests["t"].old) == len(results.tests["t"].new) == 1


async def test_float_noise_is_not_above_the_cap(tmp_path: Path):
    def paid(version: str) -> Any:
        @agent(version=version)
        async def bot(messages: Messages) -> str:
            record_usage(cost_usd=0.1)  # three of these are 0.30000000000000004
            return "ok"

        return bot

    results = await run_suite(
        suite(runs=2),
        old=paid("v1"),
        new=paid("v2"),
        concurrency=1,
        max_cost_usd=0.3,
        runs_dir=tmp_path,
    )

    assert results.stopped_reason is None
    assert len(results.tests["t"].old) == len(results.tests["t"].new) == 2


async def test_huge_costs_keep_the_total_finite(tmp_path: Path):
    def paid(version: str) -> Any:
        @agent(version=version)
        async def bot(messages: Messages) -> str:
            record_usage(cost_usd=1e308)
            return "ok"

        return bot

    results = await run_suite(suite(), old=paid("v1"), new=paid("v2"), runs_dir=tmp_path)

    assert load_results(tmp_path / results.run_id) == results


async def test_an_agent_that_cannot_be_started_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(ThreadPoolExecutor, "submit", refuse)

    with caplog.at_level(logging.ERROR), pytest.raises(AgentRunError):
        await run_suite(suite(runs=3), old=old, new=new, runs_dir=tmp_path)

    assert list(tmp_path.rglob("results.json")) == []
    assert asyncio.all_tasks() == {asyncio.current_task()}
    assert caplog.text == ""


async def test_a_suite_leaves_no_tasks_or_threads(tmp_path: Path):
    before = set(own_threads())  # other tests may still have stuck ones

    await run_suite(suite(runs=5), old=old, new=new, runs_dir=tmp_path)

    assert asyncio.all_tasks() == {asyncio.current_task()}
    for thread in set(own_threads()) - before:
        thread.join(5)
    assert set(own_threads()) - before == set()


async def test_each_stuck_thread_retires_only_its_own_pool(tmp_path: Path):
    # Two runs of one pool get stuck together: the second must not retire the
    # pool that replaced it.
    release = threading.Event()
    used: list[threading.Thread] = []

    def body(messages: Messages) -> str:
        used.append(threading.current_thread())
        if len(used) <= 2:
            release.wait(10)
        return "ok"

    try:
        results = await run_suite(
            suite(runs=20),
            old=agent(version="v1")(body),
            new=agent(version="v2")(body),
            concurrency=2,
            run_timeout_s=0.3,
            runs_dir=tmp_path,
        )
        stuck = set(used[:2])
        assert all(thread.is_alive() for thread in stuck)
        assert len(set(used[2:]) - stuck) <= 2
    finally:
        release.set()
    found = [*results.tests["t"].old, *results.tests["t"].new]
    assert sum(conversation.outcome.error is None for conversation in found) == 38


async def test_runs_made_elsewhere_are_scheduled_like_the_others(tmp_path: Path):
    """The seam that the CLI uses: interleaved, and one budget for both versions."""
    asked: list[tuple[str, int]] = []

    def version(name: str) -> Version:
        async def make(messages: list[dict[str, Any]], test_id: str, run_index: int):
            asked.append((name, run_index))
            done = await agenttrial.agent(version=name)(lambda messages: "hi").run(
                messages, test_id=test_id, run_index=run_index
            )
            return done.model_copy(update={"cost_usd": 0.01})

        return Version(name, make)

    results = await run_versions(
        suite(runs=5),
        old=version("one"),
        new=version("two"),
        concurrency=1,
        max_cost_usd=0.025,
        runs_dir=tmp_path,
    )
    assert asked == [("one", 0), ("two", 0), ("one", 1)]
    assert results.stopped_reason == "budget"


async def test_what_is_saved_is_not_what_is_returned(tmp_path: Path):
    """The command saves a redacted copy, and scores the run as it was."""

    async def make(messages: Messages, test_id: str, run_index: int) -> Any:
        said = await old.run(messages, test_id=test_id, run_index=run_index)
        return said.model_copy(update={"agent_version": "a"})

    async def other(messages: Messages, test_id: str, run_index: int) -> Any:
        said = await make(messages, test_id, run_index)
        return said.model_copy(update={"agent_version": "b"})

    def hidden(said: Any) -> Any:
        return said.model_copy(update={"id": "hidden"})

    results = await run_versions(
        suite(),
        old=Version("a", make),
        new=Version("b", other),
        runs_dir=tmp_path,
        for_disk=hidden,
    )
    saved = load_results(tmp_path / results.run_id)
    assert saved.tests["t"].old[0].id == "hidden"
    assert results.tests["t"].old[0].id != "hidden"
