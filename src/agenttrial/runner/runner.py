"""Run a suite: every test, N times on the old and on the new agent (spec 004).

Nothing from a conversation is logged here: it may hold secrets.
"""

from __future__ import annotations

import asyncio
import logging
import math
import sys
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, ParamSpec, TypeVar

from agenttrial.adapters.recorder import clean_text
from agenttrial.adapters.sdk import AgentRun, run_agent
from agenttrial.format import Conversation
from agenttrial.runner.models import RunResults, StoppedReason, TestRuns
from agenttrial.runner.store import RunStore
from agenttrial.suite import TestCase, TestSuite

_log = logging.getLogger("agenttrial")

P = ParamSpec("P")
T = TypeVar("T")

# How long a cancelled agent may clean up.
_CLEANUP_S = 5

# Makes one run: (messages, test_id, run_index). The CLI passes one that asks another process.
MakeRun = Callable[[list[dict[str, Any]], str, int], Awaitable[Conversation]]


class Version(NamedTuple):
    """One side of the comparison: its name and how its runs are made."""

    name: str
    make: MakeRun


_Run = tuple[MakeRun, list[dict[str, Any]], str, int]

# The event loop only holds weak references to tasks. Runs we stopped waiting for
# are kept here until they end.
_abandoned: set[asyncio.Task[None]] = set()


def _number(value: object) -> float:
    """`value` as a float. NaN, which fails every range check, if it isn't a number."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            return float(value)
        except OverflowError:
            pass
    return math.nan


def check_versions(old: str, new: str) -> tuple[str, str]:
    """The versions as the Conversations carry them. They must differ."""
    old, new = clean_text(old), clean_text(new)
    if old == new:
        raise ValueError(f"old and new need different versions, both are {old!r}")
    return old, new


def _plan(tests: list[TestCase], versions: tuple[Version, Version]) -> Iterator[_Run]:
    """Every run in start order: old and new take turns, so both see the same conditions."""
    for test in tests:
        if test.messages is None:
            messages = [{"role": "user", "text": test.input}]
        else:
            messages = [message.model_dump() for message in test.messages]
        for run_index in range(test.effective_runs):
            for version in versions:
                yield version.make, messages, test.id, run_index


class Threads:
    """The threads of the sync agents, from a pool of `size`.

    A thread can't be stopped. When a run is over and its thread isn't, the whole
    pool is retired, so that no later run waits for that thread. The other runs
    of the pool carry on, and its threads end as they finish. Until then they can
    be extra to the `size` of the next pool: in all there are at most 2 * `size`
    threads, plus the stuck ones.
    """

    def __init__(self, size: int) -> None:
        self._size = size
        self._pool: ThreadPoolExecutor | None = None
        self._closed = False

    def pool(self) -> ThreadPoolExecutor:
        if self._closed:
            raise RuntimeError("the suite is over")
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self._size, thread_name_prefix="agenttrial-run")
        return self._pool

    def retire(self, pool: ThreadPoolExecutor) -> None:
        if pool is self._pool:  # or it was retired before
            pool.shutdown(wait=False)
            self._pool = None

    def close(self) -> None:
        self._closed = True
        if self._pool is not None:
            self.retire(self._pool)


class _RunThread(Executor):
    """The executor of one run, to see afterwards whether its thread has ended."""

    def __init__(self, threads: Threads) -> None:
        self._threads = threads
        self._used: tuple[ThreadPoolExecutor, Future[Any]] | None = None

    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        pool = self._threads.pool()
        future = pool.submit(fn, *args, **kwargs)
        self._used = pool, future
        return future

    def finish(self) -> None:
        """Call when the run is over, before another one takes its place."""
        if self._used is not None:
            pool, future = self._used
            if not future.done():
                self._threads.retire(pool)


async def make_run(
    agent: AgentRun[..., Any],
    messages: list[dict[str, Any]],
    test_id: str,
    run_index: int,
    *,
    timeout_s: float,
    threads: Threads,
) -> Conversation:
    """One run of a loaded agent, with the runner's timeout and threads."""
    thread = _RunThread(threads)
    try:
        return await run_agent(
            agent,
            messages,
            test_id=test_id,
            run_index=run_index,
            timeout_s=timeout_s,
            cleanup_s=_CLEANUP_S,
            executor=thread,
        )
    finally:
        thread.finish()


class _Suite:
    """The runs of one suite, and what has come back from them."""

    def __init__(
        self,
        store: RunStore,
        *,
        total: int,
        max_cost_usd: float | None,
        on_progress: Callable[[int, int], object] | None,
        for_disk: Callable[[Conversation], Conversation] | None,
    ) -> None:
        self.store = store
        self.for_disk = for_disk
        self.total = total
        self.max_cost_usd = max_cost_usd
        self.on_progress = on_progress
        self.kept: list[Conversation] = []
        # The cost so far, added up as runs end: the budget is checked very often.
        self.spent = 0.0
        # What went wrong with the runner itself. The agent's crashes are results.
        self.failures: list[BaseException] = []
        self._callback_failed = False

    def total_cost_usd(self) -> float:
        try:
            return math.fsum(conversation.cost_usd or 0 for conversation in self.kept)
        except OverflowError:
            return sys.float_info.max  # JSON can't hold infinity

    @property
    def over_budget(self) -> bool:
        cap = self.max_cost_usd
        if cap is None:
            return False
        cost = self.spent  # infinity, if too big for a float
        # 0.1 + 0.1 + 0.1 is a hair more than 0.3, but that isn't overspending.
        return cost > cap and not math.isclose(cost, cap, rel_tol=1e-9)

    async def run(self, run: _Run) -> None:
        """Make one run and save it. Only ever raises CancelledError."""
        make, messages, test_id, run_index = run
        try:
            conversation = await make(messages, test_id, run_index)
            saved = conversation if self.for_disk is None else self.for_disk(conversation)
            self.store.save_conversation(saved)
            self.kept.append(conversation)
            self.spent += conversation.cost_usd or 0
            self._report()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            # Also KeyboardInterrupt and SystemExit: raised by a task, they would
            # stop the event loop before the other runs are cancelled.
            self.failures.append(exc)

    def _report(self) -> None:
        if self.on_progress is None:
            return
        try:
            self.on_progress(len(self.kept), self.total)
        except Exception as exc:
            if not self._callback_failed:  # once is enough, not once per run
                self._callback_failed = True
                _log.warning("on_progress raised %s", type(exc).__name__)

    async def run_all(self, plan: Iterator[_Run], concurrency: int) -> tuple[bool, bool]:
        """Make the runs. Returns whether the caller cancelled, and whether any never started."""
        running: set[asyncio.Task[None]] = set()
        upcoming = next(plan, None)
        cancelled = False
        try:
            while True:
                # Tasks are made only when there is room, however many runs there are.
                while (
                    upcoming is not None
                    and len(running) < concurrency
                    and not self.failures
                    and not self.over_budget
                ):
                    running.add(asyncio.create_task(self.run(upcoming)))
                    upcoming = next(plan, None)
                if not running or self.failures:
                    break
                _, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            cancelled = True

        if running:
            for task in running:
                task.cancel()
            try:
                # Bounded: run_agent gives up on an agent after _CLEANUP_S.
                await asyncio.wait(running)
            except asyncio.CancelledError:  # asked again: don't wait any longer
                cancelled = True
                for task in running:
                    _abandoned.add(task)
                    task.add_done_callback(_abandoned.discard)
        return cancelled, upcoming is not None


async def run_suite(
    suite: TestSuite,
    *,
    old: AgentRun[..., Any],
    new: AgentRun[..., Any],
    concurrency: int = 5,
    run_timeout_s: float = 120,
    max_cost_usd: float | None = None,
    on_progress: Callable[[int, int], object] | None = None,
    runs_dir: str | Path = ".agenttrial/runs",
) -> RunResults:
    """Run every test on the old and the new agent, and save every Conversation.

    At most `concurrency` runs at once, each limited to `run_timeout_s`. Once the
    reported cost is above `max_cost_usd`, no new runs start. Cancelling returns
    the partial results instead of raising CancelledError.
    """
    if not isinstance(old, AgentRun) or not isinstance(new, AgentRun):
        raise TypeError("old and new must be agents made with @agenttrial.agent")
    # Threads of our own, so that stuck ones don't fill up asyncio's pool. No pool is
    # made before a run needs one, so a bad `concurrency` is still refused below.
    threads = Threads(concurrency)

    def version(agent: AgentRun[..., Any]) -> Version:
        async def make(
            messages: list[dict[str, Any]], test_id: str, run_index: int
        ) -> Conversation:
            return await make_run(
                agent, messages, test_id, run_index, timeout_s=run_timeout_s, threads=threads
            )

        return Version(agent.version, make)

    try:
        return await run_versions(
            suite,
            old=version(old),
            new=version(new),
            concurrency=concurrency,
            run_timeout_s=run_timeout_s,
            max_cost_usd=max_cost_usd,
            on_progress=on_progress,
            runs_dir=runs_dir,
        )
    finally:
        threads.close()  # without waiting: a stuck thread must not block us


async def run_versions(
    suite: TestSuite,
    *,
    old: Version,
    new: Version,
    concurrency: int = 5,
    run_timeout_s: float = 120,
    max_cost_usd: float | None = None,
    on_progress: Callable[[int, int], object] | None = None,
    runs_dir: str | Path = ".agenttrial/runs",
    for_disk: Callable[[Conversation], Conversation] | None = None,
) -> RunResults:
    """`run_suite` for runs that are made elsewhere. Not public API.

    `run_timeout_s` is only checked here: whoever makes the runs applies it. With
    `for_disk`, what it returns is saved for a run; the results keep the run as it is.
    It must not change the version, test id or run index.
    """
    old_version, new_version = check_versions(old.name, new.name)
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
        raise ValueError("concurrency must be an int of at least 1")
    if not 0 < _number(run_timeout_s) < math.inf:
        raise ValueError("run_timeout_s must be a finite number above 0")
    if max_cost_usd is not None and not 0 <= _number(max_cost_usd) < math.inf:
        raise ValueError("max_cost_usd must be a finite number of at least 0, or None")

    tests = list(suite.tests)
    total = 2 * sum(test.effective_runs for test in tests)
    started_at = datetime.now(UTC)
    store = RunStore(
        runs_dir,
        started_at=started_at,
        old_version=old_version,
        new_version=new_version,
        test_ids=[test.id for test in tests],
    )
    task = asyncio.current_task()
    assert task is not None  # a coroutine always runs in one
    # Cancellations the caller already had. They are not ours to undo.
    requests_before = task.cancelling()

    state = _Suite(
        store,
        total=total,
        max_cost_usd=max_cost_usd,
        on_progress=on_progress,
        for_disk=for_disk,
    )
    cancelled, unstarted = await state.run_all(_plan(tests, (old, new)), concurrency)

    if cancelled:
        # We return normally, so the caller's task must not count as cancelled.
        while task.cancelling() > requests_before:
            task.uncancel()
    if state.failures:
        # Ctrl+C and exits come before anything else.
        raise next((e for e in state.failures if not isinstance(e, Exception)), state.failures[0])

    stopped_reason: StoppedReason | None = None
    if cancelled and len(state.kept) < total:
        stopped_reason = "cancelled"
    elif unstarted:
        stopped_reason = "budget"

    runs: dict[tuple[str | None, str], list[Conversation]] = {}
    for conversation in sorted(state.kept, key=lambda c: c.run_index or 0):
        runs.setdefault((conversation.test_id, conversation.agent_version), []).append(conversation)
    results = RunResults(
        run_id=store.run_id,
        started_at=started_at,
        finished_at=datetime.now(UTC),
        old_version=old_version,
        new_version=new_version,
        tests={
            test.id: TestRuns(
                test_id=test.id,
                old=runs.get((test.id, old_version), []),
                new=runs.get((test.id, new_version), []),
            )
            for test in tests
        },
        total_cost_usd=state.total_cost_usd(),
        stopped_reason=stopped_reason,
    )
    store.save_results(results)
    return results
