"""Acceptance tests for spec 004, `run_suite`: rules 1 to 10 and 12.

Rule 11 (files on disk) is in test_runner_store.py. Test names start with the rule
they prove. Agents wait for events, not for fixed times, wherever that is possible.
"""

import asyncio
import builtins
import gc
import inspect
import logging
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Coroutine, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, TypeVar

import pytest

import agenttrial
from agenttrial import Conversation, RunResults, TestSuite, TokenUsage, run_suite

# isort: split
# On its own, because ruff sorts it differently before the module exists.
from agenttrial.runner import load_results

SECRET = "sk-test-FAKE-1234567890"
TIMEOUT = 20  # only reached when something is stuck
EXAMPLE = Path(__file__).parents[2] / "examples" / "payease" / "tests.yaml"

Messages = list[dict[str, Any]]
T = TypeVar("T")


class BotError(Exception):
    pass


def loose(value: Any) -> Any:
    """Hide a type from pyright, for calls that are wrong on purpose."""
    return value


def make_suite(*tests: dict[str, Any], default_runs: int | None = None) -> TestSuite:
    data: dict[str, Any] = {"suite": "s", "tests": list(tests)}
    if default_runs is not None:
        data["defaults"] = {"runs": default_runs}
    return TestSuite.model_validate(data)


def case(test_id: str = "t", *, runs: int | None = 1) -> dict[str, Any]:
    """A test whose input is its id, so that an agent knows which test it is in."""
    data: dict[str, Any] = {"id": test_id, "input": test_id}
    if runs is not None:
        data["runs"] = runs
    return data


def make_agent(version: str, body: Callable[[Messages], str], *, is_async: bool = True) -> Any:
    """An agent that runs the same body as a sync or an async function."""

    def sync_bot(messages: Messages) -> str:
        return body(messages)

    async def async_bot(messages: Messages) -> str:
        return body(messages)

    return loose(agenttrial.agent(version=version))(async_bot if is_async else sync_bot)


def quick(version: str) -> Any:
    return make_agent(version, lambda messages: "ok")


async def limited(work: Coroutine[Any, Any, T], limit: float = TIMEOUT) -> T:
    """Await `work` in a task of its own, and fail instead of hanging."""
    task = asyncio.create_task(work)
    await asyncio.wait({task}, timeout=limit)
    if not task.done():
        task.cancel()
        pytest.fail("run_suite is stuck")
    assert not task.cancelled(), "CancelledError escaped"
    return task.result()


async def until(condition: Callable[[], object]) -> None:
    """Wait for something that another task or thread does."""
    end = time.monotonic() + TIMEOUT
    while not condition():
        assert time.monotonic() < end, "waited too long"
        await asyncio.sleep(0.005)


def conversations(results: RunResults) -> list[Conversation]:
    return [conv for runs in results.tests.values() for conv in [*runs.old, *runs.new]]


def assert_all_ok(results: RunResults, count: int) -> None:
    found = conversations(results)
    # A failed assert inside an agent ends up here, as the run's error.
    assert [conv.outcome.error for conv in found] == [None] * count
    assert results.stopped_reason is None


def assert_timed_out(conv: Conversation) -> None:
    assert conv.errored
    assert conv.outcome.error is not None
    assert conv.outcome.error.startswith("TimeoutError")


def saved(runs_dir: Path) -> RunResults:
    """Load the only run in `runs_dir`."""
    [run_dir] = runs_dir.iterdir()
    return load_results(run_dir)


@contextmanager
def released(*events: threading.Event) -> Iterator[None]:
    """Let blocked threads go in the end, or Python could not exit."""
    try:
        yield
    finally:
        for event in events:
            event.set()


@agenttrial.tool
def lookup(key: str) -> str:
    return key.upper()


both_kinds = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


# End to end: the example in the spec


async def test_e2e_spec_example(tmp_path: Path):
    @agenttrial.tool
    def check_txn_status(txn_id: str) -> dict[str, Any]:
        return {"status": "failed", "amount": 1500}

    @agenttrial.tool
    async def refund(amount: int) -> dict[str, int]:
        await asyncio.sleep(0)
        return {"refunded": amount}

    @agenttrial.tool
    def get_balance() -> int:
        return 420

    @agenttrial.tool
    def escalate(reason: str) -> str:
        return "ticket-1"

    @agenttrial.agent(version="v1")
    async def payease_bot_v1(messages: Messages) -> str:
        agenttrial.record_usage(input_tokens=100, output_tokens=10, cost_usd=0.003)
        text = messages[-1]["text"]
        if "balance" in text:
            return f"Your balance is Rs {get_balance()}"
        if "never made" in text:
            escalate("fraud")
            return "A colleague will look into it"
        amount = check_txn_status("T1")["amount"]
        await refund(amount)
        return f"Your refund of Rs {amount} is on its way"

    @agenttrial.agent(version="v2")
    def payease_bot_v2(messages: Messages) -> str:
        agenttrial.record_usage(input_tokens=50, output_tokens=5, cost_usd=0.001)
        text = messages[-1]["text"]
        if "balance" in text:
            return f"Your balance is Rs {get_balance()}"
        if "never made" in text:
            raise BotError("model overloaded")
        return "Your refund is on its way"

    suite = agenttrial.load_suite(EXAMPLE)
    results = await limited(
        run_suite(
            suite,
            old=payease_bot_v1,
            new=payease_bot_v2,
            concurrency=5,
            max_cost_usd=2.00,
            runs_dir=tmp_path,
        )
    )

    assert isinstance(results, RunResults)
    assert (results.old_version, results.new_version) == ("v1", "v2")
    assert results.stopped_reason is None
    assert results.total_cost_usd == pytest.approx(60 * 0.003 + 60 * 0.001)
    counts = {key: (len(runs.old), len(runs.new)) for key, runs in results.tests.items()}
    assert counts == {
        "refund_failed_payment": (20, 20),
        "balance_query": (20, 20),
        "unrecognised_debit": (20, 20),
    }
    refunds = results.tests["refund_failed_payment"]
    assert refunds.test_id == "refund_failed_payment"
    assert all(conv.tool_path == ["check_txn_status", "refund"] for conv in refunds.old)
    assert all(conv.tool_path == [] for conv in refunds.new)
    assert all(conv.turns[-1].text == "Your refund is on its way" for conv in refunds.new)
    debits = results.tests["unrecognised_debit"]
    assert all(conv.tool_path == ["escalate"] for conv in debits.old)
    assert {conv.outcome.error for conv in debits.new} == {"BotError: model overloaded"}
    assert load_results(tmp_path / results.run_id) == results


@pytest.mark.parametrize("name", ["run_suite", "RunResults", "TestRuns"])
def test_exports_are_public(name: str):
    assert name in agenttrial.__all__
    assert hasattr(agenttrial, name)


def test_signature_has_the_documented_defaults():
    parameters = inspect.signature(run_suite).parameters
    defaults = {name: p.default for name, p in parameters.items() if p.default is not p.empty}
    assert defaults == {
        "concurrency": 5,
        "run_timeout_s": 120,
        "max_cost_usd": None,
        "on_progress": None,
        "runs_dir": ".agenttrial/runs",
    }
    assert all(p.kind is p.KEYWORD_ONLY for name, p in parameters.items() if name != "suite")


async def test_models_reject_unknown_fields(tmp_path: Path):
    results = await limited(
        run_suite(make_suite(case()), old=quick("v1"), new=quick("v2"), runs_dir=tmp_path)
    )
    test_runs = {"test_id": "t", "old": [], "new": []}
    assert agenttrial.TestRuns.model_validate(test_runs).test_id == "t"
    with pytest.raises(ValueError, match="surprise"):
        agenttrial.TestRuns.model_validate({**test_runs, "surprise": 1})
    assert RunResults.model_validate(results.model_dump()) == results
    with pytest.raises(ValueError, match="surprise"):
        RunResults.model_validate({**results.model_dump(), "surprise": 1})


# Rule 1: how often each test runs, and what the agent gets


async def test_rule1_runs_per_test_override_the_suite_default(tmp_path: Path):
    suite = make_suite(case("own", runs=2), case("default", runs=None), default_runs=3)
    results = await limited(run_suite(suite, old=quick("v1"), new=quick("v2"), runs_dir=tmp_path))
    assert set(results.tests) == {"own", "default"}
    for test_id, runs in (("own", 2), ("default", 3)):
        found = results.tests[test_id]
        assert found.test_id == test_id
        for version, convs in (("v1", found.old), ("v2", found.new)):
            assert [conv.run_index for conv in convs] == list(range(runs))
            assert {conv.test_id for conv in convs} == {test_id}
            assert {conv.agent_version for conv in convs} == {version}
    ids = [conv.id for conv in conversations(results)]
    assert len(set(ids)) == 10


async def test_rule1_twenty_runs_when_nothing_is_set(tmp_path: Path):
    suite = make_suite(case(runs=None))
    results = await limited(run_suite(suite, old=quick("v1"), new=quick("v2"), runs_dir=tmp_path))
    assert_all_ok(results, 40)
    assert (len(results.tests["t"].old), len(results.tests["t"].new)) == (20, 20)


@both_kinds
async def test_rule1_agent_gets_the_messages_as_written(is_async: bool, tmp_path: Path):
    written = [
        {"role": "system", "text": "Be polite"},
        {"role": "user", "text": "Hi  \n"},
        {"role": "agent", "text": ""},
        {"role": "user", "text": "Mera paisa कहाँ है?"},
    ]
    suite = make_suite(
        {"id": "single", "input": " My payment failed ", "runs": 2},
        {"id": "multi", "messages": written, "runs": 2},
    )
    before = suite.model_copy(deep=True)
    seen: dict[str, list[Messages]] = {"v1": [], "v2": []}

    def body_for(version: str) -> Callable[[Messages], str]:
        def body(messages: Messages) -> str:
            seen[version].append([dict(message) for message in messages])
            # What one run does to its messages must not reach the next run.
            messages[0]["text"] = "changed"
            messages.append({"role": "user", "text": "extra"})
            return "ok"

        return body

    old, new = (make_agent(v, body_for(v), is_async=is_async) for v in ("v1", "v2"))
    results = await limited(run_suite(suite, old=old, new=new, concurrency=1, runs_dir=tmp_path))

    assert_all_ok(results, 8)
    single = [{"role": "user", "text": " My payment failed "}]
    assert seen == {version: [single, single, written, written] for version in ("v1", "v2")}
    assert suite == before
    for conv in results.tests["multi"].new:
        turns = [{"role": turn.role, "text": turn.text} for turn in conv.turns]
        assert turns == [*written, {"role": "agent", "text": "ok"}]


# Rule 2: invalid input


async def refuse(tmp_path: Path, error: type[Exception], **changes: Any) -> None:
    """`run_suite` raises `error`, runs no agent and creates nothing."""
    started: list[str] = []

    def body(messages: Messages) -> str:
        started.append("run")
        return "ok"

    arguments = {"old": make_agent("v1", body), "new": make_agent("v2", body), **changes}
    with pytest.raises(error):
        await limited(loose(run_suite)(make_suite(case()), runs_dir=tmp_path / "runs", **arguments))
    await asyncio.sleep(0)
    assert started == []
    assert list(tmp_path.iterdir()) == []


async def test_rule2_same_version_is_a_value_error(tmp_path: Path):
    await refuse(tmp_path, ValueError, old=quick("v1"), new=quick("v1"))


async def test_rule2_same_agent_twice_is_a_value_error(tmp_path: Path):
    bot = quick("v1")
    await refuse(tmp_path, ValueError, old=bot, new=bot)


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, NAN, INF, "5", None, [5]], ids=repr)
async def test_rule2_invalid_concurrency(value: object, tmp_path: Path):
    await refuse(tmp_path, ValueError, concurrency=value)


@pytest.mark.parametrize(
    "value", [0, 0.0, -1, -0.5, True, False, NAN, INF, -INF, "5", None, [5]], ids=repr
)
async def test_rule2_invalid_run_timeout(value: object, tmp_path: Path):
    await refuse(tmp_path, ValueError, run_timeout_s=value)


@pytest.mark.parametrize("value", [-1, -0.01, True, False, NAN, INF, -INF, "5", [5]], ids=repr)
async def test_rule2_invalid_max_cost(value: object, tmp_path: Path):
    await refuse(tmp_path, ValueError, max_cost_usd=value)


@pytest.mark.parametrize("side", ["old", "new"])
@pytest.mark.parametrize("kind", ["function", "async function", "look-alike", "None", "str"])
async def test_rule2_undecorated_agent_is_a_type_error(side: str, kind: str, tmp_path: Path):
    def plain(messages: Messages) -> str:
        return "ok"

    async def async_plain(messages: Messages) -> str:
        return "ok"

    class LookAlike:
        version = "v3"

        async def run(self, messages: Messages, **kwargs: Any) -> str:
            return "ok"

    kinds = {
        "function": plain,
        "async function": async_plain,
        "look-alike": LookAlike(),
        "None": None,
        "str": "v3",
    }
    await refuse(tmp_path, TypeError, **{side: kinds[kind]})


@both_kinds
async def test_rule2_huge_limits_are_valid(is_async: bool, tmp_path: Path):
    results = await limited(
        run_suite(
            make_suite(case(runs=2)),
            old=make_agent("v1", lambda messages: "ok", is_async=is_async),
            new=make_agent("v2", lambda messages: "ok", is_async=is_async),
            concurrency=1_000_000,
            run_timeout_s=1e300,
            max_cost_usd=1e300,
            runs_dir=tmp_path,
        )
    )
    assert_all_ok(results, 4)


# Rule 3: old and new take turns


INTERLEAVED = [
    (version, test_id)
    for test_id, runs in (("b", 3), ("a", 2))
    for _ in range(runs)
    for version in ("v1", "v2")
]


@both_kinds
async def test_rule3_one_at_a_time_alternates_old_and_new(is_async: bool, tmp_path: Path):
    starts: list[tuple[str, str]] = []

    def bot(version: str) -> Any:
        def body(messages: Messages) -> str:
            starts.append((version, messages[0]["text"]))
            return f"reply {len(starts)}"

        return make_agent(version, body, is_async=is_async)

    suite = make_suite(case("b", runs=3), case("a", runs=2))
    results = await limited(
        run_suite(suite, old=bot("v1"), new=bot("v2"), concurrency=1, runs_dir=tmp_path)
    )
    assert starts == INTERLEAVED
    # The runs were also filed under the index they were started with.
    assert [conv.turns[-1].text for conv in results.tests["b"].old] == [
        "reply 1",
        "reply 3",
        "reply 5",
    ]
    assert [conv.turns[-1].text for conv in results.tests["a"].new] == ["reply 8", "reply 10"]


@pytest.mark.parametrize("concurrency", [2, 3, 50])
async def test_rule3_start_order_is_the_same_with_concurrency(concurrency: int, tmp_path: Path):
    starts: list[tuple[str, str]] = []
    rng = random.Random(4)

    def bot(version: str) -> Any:
        async def body(messages: Messages) -> str:
            starts.append((version, messages[0]["text"]))
            await asyncio.sleep(rng.random() / 100)
            return "ok"

        return agenttrial.agent(version=version)(body)

    suite = make_suite(case("b", runs=3), case("a", runs=2))
    results = await limited(
        run_suite(suite, old=bot("v1"), new=bot("v2"), concurrency=concurrency, runs_dir=tmp_path)
    )
    assert_all_ok(results, 10)
    assert starts == INTERLEAVED


# Rule 4: concurrency


class Overlap:
    """Counts the runs in progress. Runs wait until `expected` of them overlap."""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.active = self.peak = 0
        self.lock = threading.Lock()
        self.reached = threading.Event()

    def enter(self) -> None:
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.active == self.expected:
                self.reached.set()

    def leave(self) -> None:
        with self.lock:
            self.active -= 1

    def bot(self, version: str, *, is_async: bool) -> Any:
        def sync_bot(messages: Messages) -> str:
            self.enter()
            try:
                assert self.reached.wait(TIMEOUT / 2), "too few runs at once"
                time.sleep(0.01)  # time for a run too many to show up
                return "ok"
            finally:
                self.leave()

        async def async_bot(messages: Messages) -> str:
            self.enter()
            try:
                await until(self.reached.is_set)
                await asyncio.sleep(0.01)
                return "ok"
            finally:
                self.leave()

        return loose(agenttrial.agent(version=version))(async_bot if is_async else sync_bot)


@both_kinds
@pytest.mark.parametrize("concurrency", [1, 3, None])
async def test_rule4_limit_is_reached_and_never_exceeded(
    concurrency: int | None, is_async: bool, tmp_path: Path
):
    expected = 5 if concurrency is None else concurrency
    overlap = Overlap(expected)
    options: dict[str, Any] = {} if concurrency is None else {"concurrency": concurrency}
    with released(overlap.reached):
        results = await limited(
            run_suite(
                make_suite(case("a", runs=4), case("b", runs=4)),
                old=overlap.bot("v1", is_async=is_async),
                new=overlap.bot("v2", is_async=is_async),
                runs_dir=tmp_path,
                **options,
            )
        )
    assert_all_ok(results, 16)
    assert overlap.peak == expected


@both_kinds
async def test_rule4_more_runs_at_once_than_the_default_thread_pool(is_async: bool, tmp_path: Path):
    # asyncio's own pool has at most 32 threads.
    overlap = Overlap(40)
    with released(overlap.reached):
        results = await limited(
            run_suite(
                make_suite(case(runs=20)),
                old=overlap.bot("v1", is_async=is_async),
                new=overlap.bot("v2", is_async=is_async),
                concurrency=40,
                runs_dir=tmp_path,
            )
        )
    assert_all_ok(results, 40)
    assert overlap.peak == 40


class Threads:
    """The threads alive during a suite that were not there before it."""

    def __init__(self) -> None:
        self.before = set(threading.enumerate())
        self.peak = 0

    def alive(self) -> set[threading.Thread]:
        return set(threading.enumerate()) - self.before

    def look(self) -> None:
        # Threads of a pool stay, so one that grows too much is seen by a later run.
        self.peak = max(self.peak, len(self.alive()))


@pytest.mark.parametrize("concurrency", [1, 4, 16])
async def test_rule4_fast_sync_agents_never_have_more_threads_than_concurrency(
    concurrency: int, tmp_path: Path
):
    threads = Threads()

    def body(messages: Messages) -> str:
        threads.look()
        return "ok"

    results = await limited(
        run_suite(
            make_suite(case(runs=100)),
            old=make_agent("v1", body, is_async=False),
            new=make_agent("v2", body, is_async=False),
            concurrency=concurrency,
            runs_dir=tmp_path,
        )
    )
    assert_all_ok(results, 200)
    assert 1 <= threads.peak <= concurrency


@pytest.mark.parametrize("ending", ["complete", "cancelled", "runner fails"])
async def test_rule4_threads_go_away_when_the_suite_ends(ending: str, tmp_path: Path):
    threads = Threads()
    release = threading.Event()
    starts: list[int] = []

    def body(messages: Messages) -> str:
        threads.look()
        starts.append(1)
        if ending == "cancelled":
            release.wait(2 * TIMEOUT)
        return "ok"

    def old_body(messages: Messages) -> str:
        if ending == "runner fails":
            # Before any v1 run is saved, a file is in the way of its directory:
            # like a full disk, but only here.
            [run_dir] = tmp_path.iterdir()
            (run_dir / "v1").touch()
        return body(messages)

    work = run_suite(
        make_suite(case(runs=10)),
        old=make_agent("v1", old_body, is_async=False),
        new=make_agent("v2", body, is_async=False),
        concurrency=3,
        runs_dir=tmp_path,
    )
    with released(release):
        if ending == "complete":
            assert_all_ok(await limited(work), 20)
        elif ending == "cancelled":
            assert (await cancel_when(lambda: starts, work)).stopped_reason == "cancelled"
        else:
            with pytest.raises(OSError):
                await limited(work)
    assert threads.peak >= 1
    await until(lambda: not threads.alive())


# Rule 5: timeouts


def stuck_agent(version: str, release: threading.Event, *, is_async: bool) -> Any:
    """Records a tool call, tokens and cost, and then never gets any further."""

    def sync_bot(messages: Messages) -> str:
        lookup("t1")
        agenttrial.record_usage(input_tokens=7, output_tokens=3, cost_usd=1.0)
        release.wait(2 * TIMEOUT)
        lookup("too late")
        agenttrial.record_usage(input_tokens=1000, output_tokens=1000, cost_usd=1000)
        return "too late"

    async def async_bot(messages: Messages) -> str:
        lookup("t1")
        agenttrial.record_usage(input_tokens=7, output_tokens=3, cost_usd=1.0)
        await asyncio.Event().wait()
        return "never"

    return loose(agenttrial.agent(version=version))(async_bot if is_async else sync_bot)


@both_kinds
async def test_rule5_timed_out_run_is_kept_with_what_it_recorded(is_async: bool, tmp_path: Path):
    release = threading.Event()
    with released(release):
        results = await limited(
            run_suite(
                make_suite(case(runs=2)),
                old=stuck_agent("v1", release, is_async=is_async),
                new=quick("v2"),
                run_timeout_s=0.5,
                runs_dir=tmp_path,
            )
        )
        found = results.tests["t"]
        assert [conv.run_index for conv in found.old] == [0, 1]
        for conv in found.old:
            assert_timed_out(conv)
            assert (conv.test_id, conv.agent_version) == ("t", "v1")
            assert conv.turns[0].text == "t"
            calls = conv.turns[-1].tool_calls
            assert [(c.name, c.args, c.result) for c in calls] == [("lookup", {"key": "t1"}, "T1")]
            assert conv.turns[-1].tokens == TokenUsage(input=7, output=3)
            assert conv.cost_usd == 1.0
        assert [conv.outcome.error for conv in found.new] == [None, None]
        assert results.total_cost_usd == 2.0
        assert results.stopped_reason is None
        assert load_results(tmp_path / results.run_id) == results


async def test_rule5_thread_that_goes_on_cannot_change_the_result(tmp_path: Path):
    release, finished = threading.Event(), threading.Event()

    @agenttrial.agent(version="v1")
    def bot(messages: Messages) -> str:
        try:
            lookup("t1")
            release.wait(2 * TIMEOUT)
            lookup("too late")
            agenttrial.record_usage(cost_usd=1000)
            return "too late"
        finally:
            finished.set()

    with released(release):
        results = await limited(
            run_suite(
                make_suite(case()), old=bot, new=quick("v2"), run_timeout_s=0.3, runs_dir=tmp_path
            )
        )
        before = results.model_copy(deep=True)
        release.set()
        await until(finished.is_set)
        await asyncio.sleep(0.02)
    assert results == before
    assert_timed_out(results.tests["t"].old[0])
    assert load_results(tmp_path / results.run_id) == before


async def test_rule5_tool_in_progress_is_kept(tmp_path: Path):
    @agenttrial.tool
    async def slow_tool(txn_id: str) -> None:
        await asyncio.Event().wait()

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        await slow_tool("T1")
        return "never"

    results = await limited(
        run_suite(
            make_suite(case()), old=bot, new=quick("v2"), run_timeout_s=0.3, runs_dir=tmp_path
        )
    )
    [conv] = results.tests["t"].old
    assert_timed_out(conv)
    [call] = conv.turns[-1].tool_calls
    assert (call.name, call.args) == ("slow_tool", {"txn_id": "T1"})


@both_kinds
async def test_rule5_cost_of_a_timed_out_run_counts_for_the_budget(is_async: bool, tmp_path: Path):
    release = threading.Event()
    with released(release):
        results = await limited(
            run_suite(
                make_suite(case(runs=3)),
                old=stuck_agent("v1", release, is_async=is_async),
                new=quick("v2"),
                concurrency=1,
                run_timeout_s=0.3,
                max_cost_usd=0.5,
                runs_dir=tmp_path,
            )
        )
    assert results.stopped_reason == "budget"
    assert results.total_cost_usd == 1.0
    [conv] = conversations(results)
    assert_timed_out(conv)


async def test_rule5_stuck_threads_do_not_delay_or_time_out_other_runs(tmp_path: Path):
    # More stuck threads than asyncio's own pool can have (32).
    release = threading.Event()

    @agenttrial.agent(version="v1")
    def old(messages: Messages) -> str:
        if messages[0]["text"] == "stuck":
            release.wait(2 * TIMEOUT)
        return "ok"

    @agenttrial.agent(version="v2")
    async def new(messages: Messages) -> str:
        # An agent may use asyncio's pool itself: it must not be full of stuck runs.
        return await asyncio.to_thread(lambda: "ok")

    with released(release):
        results = await limited(
            run_suite(
                make_suite(case("stuck", runs=40), case("after", runs=5)),
                old=old,
                new=new,
                concurrency=50,
                run_timeout_s=1.5,
                runs_dir=tmp_path,
            )
        )
        assert not release.is_set()
    assert len(results.tests["stuck"].old) == 40
    for conv in results.tests["stuck"].old:
        assert_timed_out(conv)
    others = [*results.tests["stuck"].new, *results.tests["after"].old, *results.tests["after"].new]
    assert [conv.outcome.error for conv in others] == [None] * 50


async def test_rule5_stuck_thread_gives_its_slot_back(tmp_path: Path):
    release = threading.Event()

    @agenttrial.agent(version="v1")
    def old(messages: Messages) -> str:
        if messages[0]["text"] == "stuck":
            release.wait(2 * TIMEOUT)
        return "ok"

    with released(release):
        results = await limited(
            run_suite(
                make_suite(case("stuck"), case("after", runs=3)),
                old=old,
                new=quick("v2"),
                concurrency=1,
                run_timeout_s=0.5,
                runs_dir=tmp_path,
            )
        )
    assert_timed_out(results.tests["stuck"].old[0])
    after = [*results.tests["after"].old, *results.tests["after"].new]
    assert [conv.outcome.error for conv in after] == [None] * 6


@pytest.mark.parametrize("concurrency", [1, 3])
async def test_rule5_many_stuck_threads_in_a_row_leave_room_for_later_runs(
    concurrency: int, tmp_path: Path
):
    release = threading.Event()
    threads = Threads()
    stuck = 2 * (concurrency + 1)

    def body(messages: Messages) -> str:
        threads.look()
        if messages[0]["text"] == "stuck":
            release.wait(2 * TIMEOUT)
        return "ok"

    with released(release):
        results = await limited(
            run_suite(
                make_suite(case("stuck", runs=stuck // 2), case("after", runs=60)),
                old=make_agent("v1", body, is_async=False),
                new=make_agent("v2", body, is_async=False),
                concurrency=concurrency,
                run_timeout_s=0.5,
                runs_dir=tmp_path,
            )
        )
        assert not release.is_set()
    for conv in [*results.tests["stuck"].old, *results.tests["stuck"].new]:
        assert_timed_out(conv)
    after = [*results.tests["after"].old, *results.tests["after"].new]
    assert [conv.outcome.error for conv in after] == [None] * 120
    # Stuck threads come on top of the limit, but not one thread per run.
    assert stuck <= threads.peak <= 2 * concurrency + stuck


@pytest.mark.parametrize("ending", ["cleans up", "replies", "raises"])
async def test_rule5_run_stays_a_timeout_whatever_the_agent_does_next(ending: str, tmp_path: Path):
    cleaned_up: list[bool] = []

    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
            cleaned_up.append(True)
            if ending == "raises":
                raise BotError("cleanup failed") from None
            if ending == "cleans up":
                raise
        return "a late reply"

    results = await limited(
        run_suite(
            make_suite(case(runs=2)),
            old=bot,
            new=quick("v2"),
            run_timeout_s=0.3,
            runs_dir=tmp_path,
        )
    )
    # The runner waited for the clean-up, and cancelled each run only once.
    assert cleaned_up == [True, True]
    assert len(results.tests["t"].old) == 2
    for conv in results.tests["t"].old:
        assert_timed_out(conv)
    assert [conv.outcome.error for conv in results.tests["t"].new] == [None, None]
    assert results.stopped_reason is None


@both_kinds
async def test_rule5_timeout_error_of_the_agent_is_an_ordinary_crash(
    is_async: bool, tmp_path: Path
):
    def body(messages: Messages) -> str:
        raise TimeoutError("payment gateway")

    results = await limited(
        run_suite(
            make_suite(case(runs=2)),
            old=make_agent("v1", body, is_async=is_async),
            new=quick("v2"),
            runs_dir=tmp_path,
        )
    )
    errors = [conv.outcome.error for conv in results.tests["t"].old]
    assert errors == ["TimeoutError: payment gateway"] * 2
    assert [conv.outcome.error for conv in results.tests["t"].new] == [None, None]


async def test_rule5_timeouts_inside_the_agent_still_work(tmp_path: Path):
    @agenttrial.agent(version="v1")
    async def bot(messages: Messages) -> str:
        try:
            async with asyncio.timeout(0.01):
                await asyncio.Event().wait()
        except TimeoutError:
            return "fallback"
        return "never"

    results = await limited(
        run_suite(make_suite(case(runs=2)), old=bot, new=quick("v2"), runs_dir=tmp_path)
    )
    assert_all_ok(results, 4)
    assert [conv.turns[-1].text for conv in results.tests["t"].old] == ["fallback"] * 2


async def test_rule5_and_8_agents_get_five_seconds_to_clean_up(tmp_path: Path):
    """The one slow test: a timed-out and a cancelled suite, side by side."""
    release = threading.Event()
    cleaned_up: list[str] = []
    started: list[str] = []

    def bots(name: str) -> tuple[Any, Any]:
        @agenttrial.agent(version="v1")
        async def ignores_cancelling(messages: Messages) -> str:
            started.append(name)
            while not release.is_set():
                with suppress(asyncio.CancelledError):
                    await until(release.is_set)
            return "too late"

        @agenttrial.agent(version="v2")
        async def cleans_up_slowly(messages: Messages) -> str:
            started.append(name)
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(3)
                cleaned_up.append(name)
            return "never"

        return ignores_cancelling, cleans_up_slowly

    async def timed_out() -> tuple[RunResults, float]:
        old, new = bots("timeout")
        begin = time.monotonic()
        results = await run_suite(
            make_suite(case()), old=old, new=new, run_timeout_s=0.3, runs_dir=tmp_path / "timeout"
        )
        return results, time.monotonic() - begin

    async def cancelled() -> tuple[RunResults, float]:
        old, new = bots("cancel")
        task = asyncio.create_task(
            run_suite(make_suite(case()), old=old, new=new, runs_dir=tmp_path / "cancel")
        )
        await until(lambda: started.count("cancel") == 2)
        begin = time.monotonic()
        task.cancel()
        return await task, time.monotonic() - begin

    async def both() -> list[tuple[RunResults, float]]:
        return list(await asyncio.gather(timed_out(), cancelled()))

    with released(release):
        [(timeout, timeout_s), (cancel, cancel_s)] = await limited(both())
        assert sorted(cleaned_up) == ["cancel", "timeout"]
        # About 5 s. The upper limit is wide, for slow machines.
        assert 3 < timeout_s < 10
        assert 3 < cancel_s < 10
        assert timeout.stopped_reason is None
        for conv in (*timeout.tests["t"].old, *timeout.tests["t"].new):
            assert_timed_out(conv)
        assert len(conversations(timeout)) == 2
        assert cancel.stopped_reason == "cancelled"
        assert conversations(cancel) == []
        before = timeout.model_copy(deep=True), cancel.model_copy(deep=True)
        release.set()
        await asyncio.sleep(0.05)
        assert (timeout, cancel) == before
        assert saved(tmp_path / "timeout") == timeout
        assert saved(tmp_path / "cancel") == cancel


# Rule 6: crashes, and failures of the runner itself


@both_kinds
async def test_rule6_crash_is_kept_and_the_others_go_on(is_async: bool, tmp_path: Path):
    calls: list[int] = []

    def body(messages: Messages) -> str:
        calls.append(1)
        if len(calls) == 2:
            lookup("t1")
            agenttrial.record_usage(input_tokens=1, output_tokens=2, cost_usd=0.25)
            raise BotError("boom")
        return "ok"

    def always_crashes(messages: Messages) -> str:
        raise BotError("down")

    results = await limited(
        run_suite(
            make_suite(case("a", runs=3), case("b", runs=2)),
            old=make_agent("v1", body, is_async=is_async),
            new=make_agent("v2", always_crashes, is_async=is_async),
            concurrency=1,
            runs_dir=tmp_path,
        )
    )
    old = results.tests["a"].old
    assert [conv.outcome.error for conv in old] == [None, "BotError: boom", None]
    assert old[1].errored
    assert old[1].tool_path == ["lookup"]
    assert old[1].cost_usd == 0.25
    assert [conv.run_index for conv in old] == [0, 1, 2]
    assert [conv.outcome.error for conv in results.tests["b"].old] == [None, None]
    crashed = [*results.tests["a"].new, *results.tests["b"].new]
    assert [conv.outcome.error for conv in crashed] == ["BotError: down"] * 5
    assert results.total_cost_usd == 0.25
    assert results.stopped_reason is None


async def test_rule6_shut_down_thread_pool_is_never_a_crash_of_the_agent(tmp_path: Path):
    # The spec leaves open whether the runner needs asyncio's pool. If it does, it
    # raises; if not, the runs work. Blaming the agent is the one wrong answer.
    pool = ThreadPoolExecutor(max_workers=1)
    pool.shutdown()
    asyncio.get_running_loop().set_default_executor(pool)
    bot = make_agent("v1", lambda messages: "ok", is_async=False)
    try:
        results = await limited(
            run_suite(make_suite(case(runs=2)), old=bot, new=quick("v2"), runs_dir=tmp_path)
        )
    except RuntimeError:  # AgentRunError is one
        assert list(tmp_path.rglob("results.json")) == []
    else:
        assert_all_ok(results, 4)


async def test_rule6_failure_of_the_runner_cancels_the_runs_and_raises(tmp_path: Path):
    starts: list[str] = []
    cancelled: list[bool] = []

    @agenttrial.agent(version="v1")
    async def old(messages: Messages) -> str:
        starts.append("v1")
        if len(starts) > 1:
            # Something in the way of this run's file: like a full disk, but only here.
            await until(lambda: list(tmp_path.glob("*/v1/t/0.json")))
            [first] = tmp_path.glob("*/v1/t/0.json")
            first.with_name("1.json").mkdir()
            (first.with_name("1.json") / "keep").touch()
        return "ok"

    @agenttrial.agent(version="v2")
    async def new(messages: Messages) -> str:
        starts.append("v2")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return "never"

    with pytest.raises((OSError, RuntimeError)):
        await limited(
            run_suite(make_suite(case(runs=5)), old=old, new=new, concurrency=2, runs_dir=tmp_path)
        )
    assert cancelled == [True]
    await asyncio.sleep(0.05)
    assert starts == ["v1", "v2", "v1"]
    [run_dir] = tmp_path.iterdir()
    first = Conversation.from_json((run_dir / "v1" / "t" / "0.json").read_bytes())
    assert (first.run_index, first.outcome.error) == (0, None)
    assert not (run_dir / "results.json").exists()


# Rule 7: the budget. The costs are exact in binary, so sums are exact too.


def paid_agent(version: str, starts: list[str], cost: float | None = 0.25) -> Any:
    def body(messages: Messages) -> str:
        starts.append(version)
        if cost is not None:
            agenttrial.record_usage(cost_usd=cost)
        return "ok"

    return make_agent(version, body)


@pytest.mark.parametrize(
    ("cap", "runs", "reason"),
    [
        (0.74, 3, "budget"),
        (0.75, 4, "budget"),  # exactly the cap is not above it
        (0.5, 3, "budget"),
        (0, 1, "budget"),
        (1.5, 6, None),
        (1.49, 6, None),  # passed by the last run: nothing was left to stop
        (1.25, 6, None),
        (100, 6, None),
        (None, 6, None),
    ],
)
async def test_rule7_stops_once_the_cost_is_above_the_cap(
    cap: float | None, runs: int, reason: str | None, tmp_path: Path
):
    starts: list[str] = []
    results = await limited(
        run_suite(
            make_suite(case("a", runs=2), case("b", runs=1)),
            old=paid_agent("v1", starts),
            new=paid_agent("v2", starts),
            concurrency=1,
            max_cost_usd=cap,
            runs_dir=tmp_path,
        )
    )
    assert starts == ["v1", "v2", "v1", "v2", "v1", "v2"][:runs]
    assert len(conversations(results)) == runs
    assert results.total_cost_usd == runs * 0.25
    assert results.stopped_reason == reason
    assert set(results.tests) == {"a", "b"}
    assert load_results(tmp_path / results.run_id) == results


async def test_rule7_running_runs_finish_and_are_kept(tmp_path: Path):
    over_budget = asyncio.Event()
    starts: list[str] = []

    @agenttrial.agent(version="v1")
    async def old(messages: Messages) -> str:
        starts.append("v1")
        agenttrial.record_usage(cost_usd=1.0)
        return "expensive"

    @agenttrial.agent(version="v2")
    async def new(messages: Messages) -> str:
        starts.append("v2")
        await over_budget.wait()
        await asyncio.sleep(0.05)
        agenttrial.record_usage(cost_usd=0.5)
        return "finished"

    results = await limited(
        run_suite(
            make_suite(case(runs=3)),
            old=old,
            new=new,
            concurrency=2,
            max_cost_usd=0.75,
            on_progress=lambda done, total: over_budget.set(),
            runs_dir=tmp_path,
        )
    )
    assert starts == ["v1", "v2"]
    assert [conv.turns[-1].text for conv in results.tests["t"].old] == ["expensive"]
    assert [conv.turns[-1].text for conv in results.tests["t"].new] == ["finished"]
    assert results.total_cost_usd == 1.5
    assert results.stopped_reason == "budget"


async def test_rule7_suite_is_complete_if_all_runs_had_started(tmp_path: Path):
    starts: list[str] = []
    results = await limited(
        run_suite(
            make_suite(case(runs=2)),
            old=paid_agent("v1", starts),
            new=paid_agent("v2", starts),
            concurrency=4,
            max_cost_usd=0.1,
            runs_dir=tmp_path,
        )
    )
    assert_all_ok(results, 4)
    assert results.total_cost_usd == 1.0


@pytest.mark.parametrize("cost", [None, 0])
async def test_rule7_unreported_and_zero_cost_never_pass_a_cap_of_zero(
    cost: float | None, tmp_path: Path
):
    results = await limited(
        run_suite(
            make_suite(case(runs=3)),
            old=paid_agent("v1", [], cost),
            new=paid_agent("v2", [], cost),
            concurrency=1,
            max_cost_usd=0,
            runs_dir=tmp_path,
        )
    )
    assert_all_ok(results, 6)
    assert results.total_cost_usd == 0
    assert {conv.cost_usd for conv in conversations(results)} == {cost}


async def test_rule7_crashed_runs_count_for_the_budget(tmp_path: Path):
    def body(messages: Messages) -> str:
        agenttrial.record_usage(cost_usd=1.0)
        raise BotError("boom")

    results = await limited(
        run_suite(
            make_suite(case(runs=3)),
            old=make_agent("v1", body),
            new=quick("v2"),
            concurrency=1,
            max_cost_usd=0.5,
            runs_dir=tmp_path,
        )
    )
    assert [conv.outcome.error for conv in conversations(results)] == ["BotError: boom"]
    assert (results.total_cost_usd, results.stopped_reason) == (1.0, "budget")


async def test_rule7_float_noise_is_not_above_the_cap(tmp_path: Path):
    # Adding 0.1 a hundred times gives a little more or less than 10.
    starts: list[str] = []
    results = await limited(
        run_suite(
            make_suite(case(runs=60)),
            old=paid_agent("v1", starts, 0.1),
            new=paid_agent("v2", starts, 0.1),
            concurrency=1,
            max_cost_usd=10,
            runs_dir=tmp_path,
        )
    )
    assert len(starts) == len(conversations(results)) == 101
    assert results.stopped_reason == "budget"
    assert results.total_cost_usd == pytest.approx(10.1, rel=1e-9)


async def test_rule7_costs_too_big_for_a_float_still_stop_the_suite(tmp_path: Path):
    starts: list[str] = []
    results = await limited(
        run_suite(
            make_suite(case(runs=3)),
            old=paid_agent("v1", starts, 1e308),
            new=paid_agent("v2", starts, 1e308),
            concurrency=1,
            max_cost_usd=1.5e308,
            runs_dir=tmp_path,
        )
    )
    assert starts == ["v1", "v2"]
    assert results.stopped_reason == "budget"
    assert 1.5e308 < results.total_cost_usd < INF
    assert load_results(tmp_path / results.run_id) == results


async def test_rule7_work_to_track_the_cost_is_linear_in_the_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Counts steps instead of seconds: costs read, and numbers added up."""
    runs = 400
    steps = 0
    read, add, add_exactly = Conversation.__getattribute__, builtins.sum, math.fsum

    def counting_read(conv: Conversation, name: str) -> Any:
        nonlocal steps
        steps += name == "cost_usd"
        return read(conv, name)

    def counted(numbers: Iterable[Any]) -> list[Any]:
        nonlocal steps
        found = list(numbers)
        steps += len(found)
        return found

    starts: list[str] = []
    with monkeypatch.context() as patch:
        patch.setattr(Conversation, "__getattribute__", counting_read)
        patch.setattr(builtins, "sum", lambda numbers, start=0: add(counted(numbers), start))
        patch.setattr(math, "fsum", lambda numbers: add_exactly(counted(numbers)))
        results = await limited(
            run_suite(
                make_suite(case(runs=runs // 2)),
                old=paid_agent("v1", starts),
                new=paid_agent("v2", starts, 0.5),
                max_cost_usd=1000,
                runs_dir=tmp_path,
            )
        )
    assert_all_ok(results, runs)
    assert results.total_cost_usd == 150
    # Adding everything up again for each run takes over runs * runs / 2 = 80,000.
    assert steps <= 20 * runs


# Rule 8: cancelling


async def cancel_when(ready: Callable[[], object], work: Coroutine[Any, Any, T]) -> T:
    """Cancel the task that awaits `work`, and check that task is as good as new."""

    async def caller() -> T:
        result = await work
        task = asyncio.current_task()
        assert task is not None
        assert task.cancelling() == 0, "the caller's task still counts as cancelled"
        await asyncio.sleep(0)
        return result

    async def cancel() -> T:
        task = asyncio.create_task(caller())
        await asyncio.sleep(0)
        await until(lambda: ready() or task.done())
        assert not task.done(), "the suite ended before it was cancelled"
        task.cancel()
        await asyncio.wait({task})
        assert not task.cancelled(), "run_suite raised CancelledError"
        return task.result()

    return await limited(cancel())


async def test_rule8_cancelling_returns_the_partial_results(tmp_path: Path):
    starts: list[str] = []
    cleaned_up: list[str] = []

    def bot(version: str) -> Any:
        async def body(messages: Messages) -> str:
            starts.append(version)
            if len(starts) > 2:
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0.02)
                    cleaned_up.append(version)
            agenttrial.record_usage(cost_usd=0.25)
            return "ok"

        return agenttrial.agent(version=version)(body)

    results = await cancel_when(
        lambda: len(starts) == 4,
        run_suite(
            make_suite(case("a", runs=3), case("b", runs=2)),
            old=bot("v1"),
            new=bot("v2"),
            concurrency=2,
            runs_dir=tmp_path,
        ),
    )

    assert results.stopped_reason == "cancelled"
    assert sorted(cleaned_up) == ["v1", "v2"]
    assert set(results.tests) == {"a", "b"}
    for convs in (results.tests["a"].old, results.tests["a"].new):
        assert [(conv.run_index, conv.outcome.error) for conv in convs] == [(0, None)]
    assert (results.tests["b"].old, results.tests["b"].new) == ([], [])
    assert results.total_cost_usd == 0.5
    assert saved(tmp_path) == results
    await asyncio.sleep(0.05)
    assert len(starts) == 4


async def test_rule8_cancelling_does_not_wait_for_a_sync_agent(tmp_path: Path):
    release = threading.Event()
    starts: list[str] = []

    @agenttrial.agent(version="v1")
    def old(messages: Messages) -> str:
        starts.append("v1")
        release.wait(2 * TIMEOUT)
        return "too late"

    with released(release):
        results = await cancel_when(
            lambda: starts,
            run_suite(
                make_suite(case(runs=2)),
                old=old,
                new=quick("v2"),
                concurrency=1,
                runs_dir=tmp_path,
            ),
        )
        assert not release.is_set()
        assert results.stopped_reason == "cancelled"
        assert conversations(results) == []
        assert saved(tmp_path) == results
    await asyncio.sleep(0.05)
    assert starts == ["v1"]
    assert conversations(results) == []


async def test_rule8_cancelled_before_the_first_run(tmp_path: Path):
    def bot(version: str) -> Any:
        async def body(messages: Messages) -> str:
            await asyncio.Event().wait()
            return "never"

        return agenttrial.agent(version=version)(body)

    results = await cancel_when(
        lambda: True,  # run_suite was called, but has hardly begun
        run_suite(
            make_suite(case("a"), case("b")), old=bot("v1"), new=bot("v2"), runs_dir=tmp_path
        ),
    )
    assert results.stopped_reason == "cancelled"
    assert set(results.tests) == {"a", "b"}
    assert conversations(results) == []
    assert results.total_cost_usd == 0
    assert saved(tmp_path) == results


async def run_when_already_cancelled(
    work: Coroutine[Any, Any, T], *, delivered: bool, ready: Callable[[], object], requests: int
) -> T:
    """Await `work` in a task that was cancelled before, and cancel it `requests` times more.

    Checks that the task still counts as cancelled once, as before `work`.
    """

    async def caller() -> T:
        task = asyncio.current_task()
        assert task is not None
        if delivered:  # like a clean-up in an `except` or `finally`
            with suppress(asyncio.CancelledError):
                await asyncio.Event().wait()
        else:
            task.cancel()
        assert task.cancelling() == 1
        result = await work
        assert task.cancelling() == 1, "not the number of requests from before run_suite"
        await asyncio.sleep(0)  # nothing is left to be raised either
        return result

    async def cancel() -> T:
        task = asyncio.create_task(caller())
        await asyncio.sleep(0)
        if delivered:
            task.cancel()
        if requests:
            await until(lambda: ready() or task.done())
            assert not task.done(), "the suite ended before it was cancelled"
            for _ in range(requests):
                task.cancel()
        await asyncio.wait({task})
        assert not task.cancelled(), "run_suite raised CancelledError"
        return task.result()

    return await limited(cancel())


async def test_rule8_suite_in_the_clean_up_of_a_cancelled_task_is_complete(tmp_path: Path):
    results = await run_when_already_cancelled(
        run_suite(make_suite(case(runs=2)), old=quick("v1"), new=quick("v2"), runs_dir=tmp_path),
        delivered=True,
        ready=lambda: True,
        requests=0,
    )
    assert_all_ok(results, 4)
    assert saved(tmp_path) == results


@pytest.mark.parametrize("requests", [1, 2])
async def test_rule8_cancelling_again_only_undoes_the_new_requests(requests: int, tmp_path: Path):
    starts: list[str] = []

    @agenttrial.agent(version="v1")
    async def old(messages: Messages) -> str:
        starts.append("v1")
        if len(starts) > 1:
            await asyncio.Event().wait()
        return "ok"

    results = await run_when_already_cancelled(
        run_suite(
            make_suite(case(runs=3)), old=old, new=quick("v2"), concurrency=1, runs_dir=tmp_path
        ),
        delivered=True,
        ready=lambda: len(starts) == 2,
        requests=requests,
    )
    assert results.stopped_reason == "cancelled"
    found = [(conv.agent_version, conv.run_index) for conv in conversations(results)]
    assert found == [("v1", 0), ("v2", 0)]
    assert saved(tmp_path) == results


async def test_rule8_request_still_pending_when_the_suite_starts_is_kept(tmp_path: Path):
    @agenttrial.agent(version="v1")
    async def old(messages: Messages) -> str:
        await asyncio.Event().wait()
        return "never"

    results = await run_when_already_cancelled(
        run_suite(make_suite(case(runs=2)), old=old, new=quick("v2"), runs_dir=tmp_path),
        delivered=False,
        ready=lambda: True,
        requests=0,
    )
    assert results.stopped_reason == "cancelled"
    assert results.tests["t"].old == []
    assert saved(tmp_path) == results


SIGINT_SCRIPT = """
import asyncio
import signal
import sys

import agenttrial

# A parent that runs in the background may have turned Ctrl+C off.
signal.signal(signal.SIGINT, signal.default_int_handler)
calls = []


@agenttrial.agent(version="v1")
async def old(messages):
    calls.append(1)
    if len(calls) > 1:
        print("READY", flush=True)
        await asyncio.Event().wait()
    return "ok"


@agenttrial.agent(version="v2")
async def new(messages):
    return "ok"


suite = agenttrial.TestSuite.model_validate(
    {"suite": "s", "tests": [{"id": "a", "input": "a", "runs": 3}, {"id": "b", "input": "b"}]}
)
asyncio.run(agenttrial.run_suite(suite, old=old, new=new, concurrency=1, runs_dir=sys.argv[1]))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows can't send SIGINT to one process")
def test_rule8_ctrl_c_leaves_results_that_can_be_loaded(tmp_path: Path):
    script = tmp_path / "script.py"
    script.write_text(SIGINT_SCRIPT, encoding="utf-8")
    runs_dir = tmp_path / "runs"
    process = subprocess.Popen(
        [sys.executable, str(script), str(runs_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Ends the script if it is stuck, which also ends the readline below.
    guard = threading.Timer(TIMEOUT, process.kill)
    guard.start()
    try:
        assert process.stdout is not None
        ready = process.stdout.readline()
        if ready.strip() == "READY":
            os.kill(process.pid, signal.SIGINT)
        _, errors = process.communicate()
    finally:
        guard.cancel()
        process.kill()
        process.wait()
    assert ready.strip() == "READY", errors
    assert process.returncode != -signal.SIGKILL, "the script was stuck"

    results = saved(runs_dir)
    assert results.stopped_reason == "cancelled"
    assert [conv.run_index for conv in results.tests["a"].old] == [0]
    assert [conv.run_index for conv in results.tests["a"].new] == [0]
    assert (results.tests["b"].old, results.tests["b"].new) == ([], [])


# Rule 9: the order of the results


async def test_rule9_results_are_in_run_order_whatever_finished_first(tmp_path: Path):
    runs = 6
    # Run number `order[0]` ends first, then `order[1]`, and so on.
    order = list(range(2 * runs))
    random.Random(9).shuffle(order)
    gates = [asyncio.Event() for _ in order]
    starts = {"v1": 0, "v2": 0}
    finished: list[int] = []

    def bot(version: str, offset: int) -> Any:
        async def body(messages: Messages) -> str:
            index = starts[version]
            starts[version] += 1
            if sum(starts.values()) == len(order):
                gates[order[0]].set()
            number = 2 * index + offset
            await gates[number].wait()
            finished.append(number)
            if len(finished) < len(order):
                gates[order[len(finished)]].set()
            return f"{version} {index}"

        return agenttrial.agent(version=version)(body)

    results = await limited(
        run_suite(
            make_suite(case(runs=runs)),
            old=bot("v1", 0),
            new=bot("v2", 1),
            concurrency=2 * runs,
            runs_dir=tmp_path,
        )
    )
    assert_all_ok(results, 2 * runs)
    assert finished == order
    for version, convs in (("v1", results.tests["t"].old), ("v2", results.tests["t"].new)):
        assert [conv.run_index for conv in convs] == list(range(runs))
        assert [conv.turns[-1].text for conv in convs] == [f"{version} {i}" for i in range(runs)]


# Rule 10: progress


@pytest.mark.parametrize("concurrency", [1, 4])
async def test_rule10_progress_counts_every_run_of_both_versions(concurrency: int, tmp_path: Path):
    @agenttrial.agent(version="v1")
    async def old(messages: Messages) -> str:
        if messages[0]["text"] == "crash":
            raise BotError("boom")
        if messages[0]["text"] == "timeout":
            await asyncio.Event().wait()
        return "ok"

    progress: list[tuple[int, int]] = []
    await limited(
        run_suite(
            make_suite(case("ok", runs=3), case("crash", runs=2), case("timeout", runs=1)),
            old=old,
            new=quick("v2"),
            concurrency=concurrency,
            run_timeout_s=0.3,
            on_progress=lambda done, total: progress.append((done, total)),
            runs_dir=tmp_path,
        )
    )
    assert progress == [(done, 12) for done in range(1, 13)]


async def test_rule10_raising_callback_is_logged_by_type_and_ignored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    class CallbackError(Exception):
        pass

    calls: list[int] = []

    def on_progress(done: int, total: int) -> None:
        calls.append(done)
        raise CallbackError(SECRET)

    with caplog.at_level(logging.DEBUG):
        results = await limited(
            run_suite(
                make_suite(case(runs=3)),
                old=quick("v1"),
                new=quick("v2"),
                on_progress=on_progress,
                runs_dir=tmp_path,
            )
        )
    assert_all_ok(results, 6)
    assert calls == [1, 2, 3, 4, 5, 6]
    assert "CallbackError" in caplog.text
    assert SECRET not in caplog.text
    assert load_results(tmp_path / results.run_id) == results


# Rule 12: logs


async def test_rule12_conversation_contents_are_not_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
):
    @agenttrial.tool
    def secret_tool(key: str) -> str:
        return f"result {SECRET}"

    @agenttrial.agent(version="v1")
    async def old(messages: Messages) -> str:
        secret_tool(SECRET)
        kind = messages[0]["text"].split()[0]
        if kind == "crash":
            raise BotError(SECRET)
        if kind == "timeout":
            try:
                await asyncio.Event().wait()
            finally:
                raise BotError(f"cleanup {SECRET}")
        return f"reply {SECRET}"

    @agenttrial.agent(version="v2")
    def new(messages: Messages) -> str:
        secret_tool(SECRET)
        raise BotError(SECRET)

    tests = [
        {"id": kind, "input": f"{kind} {SECRET}", "runs": 2} for kind in ("ok", "crash", "timeout")
    ]
    with caplog.at_level(logging.INFO):
        results = await limited(
            run_suite(make_suite(*tests), old=old, new=new, run_timeout_s=0.3, runs_dir=tmp_path)
        )
        assert SECRET in results.model_dump_json()
        load_results(tmp_path / results.run_id)
        # A forgotten task logs its exception when it is collected.
        await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)
    assert SECRET not in caplog.text
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err
