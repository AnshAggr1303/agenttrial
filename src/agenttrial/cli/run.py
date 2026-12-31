"""`agenttrial run`: suite, runs, scores, verdicts, paths, and Ctrl+C in between."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Coroutine, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any, TypeVar

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from agenttrial.adapters.recorder import clean_text
from agenttrial.adapters.sdk import AgentRun
from agenttrial.cli.agents import loaded_agents
from agenttrial.cli.config import Settings
from agenttrial.cli.report import Report, build_report, save_report
from agenttrial.cli.text import CliError, clean
from agenttrial.diff import diff_paths
from agenttrial.evals import AnthropicJudge, Judge, JudgeResult, ScoreReport, score_results
from agenttrial.format import Conversation
from agenttrial.runner import RunResults, run_suite
from agenttrial.suite import TestSuite, load_suite
from agenttrial.verdict import decide

T = TypeVar("T")

_CACHE = ".agenttrial/cache"


class _Judge:
    """The configured judge, which counts its calls and can be shut off.

    After Ctrl+C no new call may be made. With the same identity, cached answers
    still count, and every other run becomes a judge error, which the verdict
    engine already treats with care.
    """

    def __init__(self, inner: AnthropicJudge) -> None:
        self.identity = inner.identity
        self.blocked = False
        self.calls = 0
        self._inner = inner

    async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
        if self.blocked:
            raise RuntimeError("interrupted before this run was judged")
        self.calls += 1
        return await self._inner.grade(rubric, conversation)


def _judge(name: str | None) -> _Judge | None:
    if name is None:
        return None
    provider, _, model = name.partition(":")
    if provider != "anthropic" or not model.strip():
        raise CliError(f"--judge / judge: expected anthropic:<model>, got {name!r}")
    try:
        return _Judge(AnthropicJudge(model))
    except (ImportError, ValueError) as exc:
        raise CliError(f"judge: {exc}") from None


@dataclass
class Job:
    """A run that has been checked: nothing is left that could stop it before it starts."""

    settings: Settings
    suite: TestSuite
    old: AgentRun
    new: AgentRun
    judge: _Judge | None
    out_dir: Path  # absolute: an agent may change the current directory
    cache_dir: Path
    late_imports: Callable[[], list[str]]


@contextlib.contextmanager
def prepare(settings: Settings, bases: dict[str, Path]) -> Iterator[Job]:
    """Load and check everything, before the first agent call costs anything.

    The agents' modules are kept apart until the block ends.
    """
    missing = [side for side in ("old", "new") if getattr(settings, side) is None]
    if missing:
        flags = " and ".join(f"--{side}" for side in missing)
        raise CliError(f"missing {flags}: give an agent, or set it in agenttrial.yaml")
    assert settings.old is not None and settings.new is not None
    suite = load_suite(settings.suite)
    if settings.runs is not None:
        cases = [case.model_copy(update={"runs": settings.runs}) for case in suite.tests]
        suite = suite.model_copy(update={"tests": cases})
    judge = _judge(settings.judge)
    out_dir, cache_dir = Path(settings.out_dir).absolute(), Path(_CACHE).absolute()
    with loaded_agents(
        settings.old, settings.new, old_base=bases["old"], new_base=bases["new"]
    ) as agents:
        old, new = agents.old, agents.new
        if clean_text(old.version) == clean_text(new.version):
            raise CliError(f"old and new need different versions, both are {old.version!r}")
        _warn_of_environment(agents.differing)
        yield Job(settings, suite, old, new, judge, out_dir, cache_dir, agents.late_imports)


def _warn_of_environment(names: list[str]) -> None:
    # Names only: a value may be a key.
    if names:
        print(
            f"warning: {clean(', '.join(names), 500)}: environment variables that old and new "
            "changed differently while loading. During the runs both versions see the same value.",
            file=sys.stderr,
        )


def _warn_of_late_imports(job: Job) -> None:
    names = job.late_imports()
    if names:
        print(
            f"warning: {clean(', '.join(names), 500)}: first imported during the runs, from "
            "inside a checkout. Old and new may have used the same code.",
            file=sys.stderr,
        )


class _Interrupt:
    """The first Ctrl+C cancels what is running, the second ends the process."""

    def __init__(self, job: Job, quiet: bool) -> None:
        self.count = 0
        self._job = job
        self._quiet = quiet
        self._task: asyncio.Task[Any] | None = None

    def install(self) -> None:
        # Two registrations, because each alone misses a case. add_signal_handler makes
        # asyncio set the wakeup fd, so that a Ctrl+C arriving just before the loop
        # goes to sleep still wakes it. signal.signal then replaces the handler and
        # keeps that fd: ours also runs while an agent blocks the event loop, so
        # that a second Ctrl+C always gets through.
        if threading.current_thread() is not threading.main_thread():
            return
        loop = asyncio.get_running_loop()

        def handle(signum: int, frame: FrameType | None) -> None:
            self.count += 1
            if self.count > 1:
                os._exit(130)
            loop.call_soon_threadsafe(self._stop)

        # Windows has no add_signal_handler; its default loop sets a wakeup fd itself.
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(signal.SIGINT, lambda: None)
        signal.signal(signal.SIGINT, handle)

    def _stop(self) -> None:
        if self._job.judge is not None:
            self._job.judge.blocked = True
        if not self._quiet and sys.stderr.isatty():
            print("stopping; press Ctrl+C again to quit at once", file=sys.stderr)
        self._cancel()

    def _cancel(self) -> None:
        # Once only: to run_suite a second cancel means "don't wait for the agents".
        task, self._task = self._task, None
        if task is not None:
            task.cancel()

    async def cancellable(self, work: Coroutine[Any, Any, T]) -> T:
        task = asyncio.create_task(work)
        await asyncio.sleep(0)  # started: run_suite can now hand back what it has
        self._task = task
        if self.count:
            self._cancel()
        try:
            return await task
        finally:
            self._task = None


async def _runs(job: Job, interrupt: _Interrupt, quiet: bool) -> RunResults:
    settings = job.settings

    def start(on_progress: Callable[[int, int], object] | None) -> Coroutine[Any, Any, RunResults]:
        return run_suite(
            job.suite,
            old=job.old,
            new=job.new,
            concurrency=settings.concurrency,
            run_timeout_s=settings.run_timeout_s,
            max_cost_usd=settings.max_cost_usd,
            on_progress=on_progress,
            runs_dir=job.out_dir,
        )

    if quiet or not sys.stderr.isatty():
        return await interrupt.cancellable(start(None))
    columns = (
        TextColumn("running"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    # The agent's prints stay where they are: stdout must not end up on stderr.
    with Progress(
        *columns,
        console=Console(stderr=True),
        transient=True,
        redirect_stdout=False,
        redirect_stderr=False,
    ) as progress:
        bar = progress.add_task("", total=2 * sum(t.effective_runs for t in job.suite.tests))
        return await interrupt.cancellable(
            start(lambda done, total: progress.update(bar, completed=done))
        )


async def _scores(job: Job, results: RunResults, interrupt: _Interrupt) -> ScoreReport:
    judge: Judge | None = job.judge

    def score() -> Coroutine[Any, Any, ScoreReport]:
        return score_results(
            results,
            job.suite,
            judge=judge,
            concurrency=job.settings.concurrency,
            cache_dir=job.cache_dir,
        )

    if not interrupt.count:
        try:
            return await interrupt.cancellable(score())
        except asyncio.CancelledError:
            if not interrupt.count:
                raise
    return await score()  # the judge is shut off, so this is quick


async def _pipeline(job: Job, quiet: bool, finish: Callable[[Report], None]) -> Report:
    interrupt = _Interrupt(job, quiet)
    interrupt.install()
    results = await _runs(job, interrupt, quiet)
    _warn_of_late_imports(job)  # before judging, which imports on its own
    scores = await _scores(job, results, interrupt)
    settings = job.settings
    verdict = decide(
        results,
        scores,
        confidence=settings.confidence,
        margin=settings.margin,
        k=settings.k,
        correction=settings.correction,
    )
    report = build_report(
        suite=job.suite,
        results=results,
        scores=scores,
        verdict=verdict,
        diffs=diff_paths(results),
        settings=settings,
        run_dir=str(Path(settings.out_dir) / results.run_id),
        judge_calls=job.judge.calls if job.judge else 0,
        interrupted=interrupt.count > 0,
    )
    save_report(report, job.out_dir / results.run_id)
    finish(report)
    if report.interrupted:
        await _leave_if_stuck()
    return report


async def _leave_if_stuck() -> None:
    """End the process now if something would keep it alive after Ctrl+C.

    Python waits for the thread of a sync agent, and asyncio for a task that
    ignores being cancelled. Neither can be stopped from outside.
    """
    tasks = asyncio.all_tasks() - {asyncio.current_task()}
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.wait(tasks, timeout=0.5)
    deadline = time.monotonic() + 0.5
    threads = [
        thread
        for thread in threading.enumerate()
        if thread is not threading.main_thread() and not thread.daemon
    ]
    for thread in threads:
        thread.join(max(deadline - time.monotonic(), 0))
    if any(not task.done() for task in tasks) or any(thread.is_alive() for thread in threads):
        for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
            if stream is not None:
                stream.flush()
        os._exit(130)


def execute(job: Job, *, quiet: bool, finish: Callable[[Report], None]) -> Report:
    """Run the job, save its report and hand it to `finish`."""
    previous = signal.getsignal(signal.SIGINT)
    try:
        return asyncio.run(_pipeline(job, quiet, finish))
    finally:
        # Restored only now: a second Ctrl+C must work while asyncio shuts down.
        if previous is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, previous)
