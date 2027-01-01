"""`agenttrial run`: suite, runs, scores, verdicts, paths, and Ctrl+C in between."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import threading
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any, TypeVar

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from agenttrial.cli.agents import Reference, parse_reference
from agenttrial.cli.checkouts import Layout, layout, shared_files
from agenttrial.cli.config import Settings
from agenttrial.cli.report import Report, build_report, save_report
from agenttrial.cli.text import CliError, clean, redact_conversation
from agenttrial.cli.versions import SIDES, Versions
from agenttrial.diff import diff_paths
from agenttrial.evals import AnthropicJudge, Judge, JudgeResult, ScoreReport, score_results
from agenttrial.format import Conversation
from agenttrial.runner import RunResults
from agenttrial.runner.runner import check_versions, run_versions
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
    """A run that has been checked, up to what only loading the agents can tell."""

    settings: Settings
    suite: TestSuite
    references: tuple[Reference, Reference]
    layout: Layout
    judge: _Judge | None
    out_dir: Path
    cache_dir: Path


def _given_directory(side: str, value: str | None) -> Path | None:
    if value is None:
        return None
    if not os.path.isdir(value):
        raise CliError(f"--{side}-dir / {side}_dir: not a directory: {value}")
    return Path(os.path.realpath(value))


def prepare(settings: Settings, bases: dict[str, Path]) -> Job:
    """Check everything that needs no agent code. `bases`: where module names start."""
    missing = [side for side in SIDES if getattr(settings, side) is None]
    if missing:
        flags = " and ".join(f"--{side}" for side in missing)
        raise CliError(f"missing {flags}: give an agent, or set it in agenttrial.yaml")
    assert settings.old is not None and settings.new is not None
    suite = load_suite(settings.suite)
    if settings.runs is not None:
        cases = [case.model_copy(update={"runs": settings.runs}) for case in suite.tests]
        suite = suite.model_copy(update={"tests": cases})
    judge = _judge(settings.judge)
    old_dir = _given_directory("old", settings.old_dir)
    new_dir = _given_directory("new", settings.new_dir)
    references = (
        parse_reference(settings.old, bases["old"]),
        parse_reference(settings.new, bases["new"]),
    )
    places = layout(references, (old_dir, new_dir), Path.cwd())
    out_dir, cache_dir = Path(settings.out_dir).absolute(), Path(_CACHE).absolute()
    return Job(settings, suite, references, places, judge, out_dir, cache_dir)


class _Interrupt:
    """The first Ctrl+C cancels what is running, the second ends the process."""

    def __init__(self, job: Job, versions: Versions, quiet: bool) -> None:
        self.count = 0
        self._job = job
        self._versions = versions
        self._quiet = quiet
        self._task: asyncio.Task[Any] | None = None

    def install(self) -> None:
        # Two registrations, because each alone misses a case. add_signal_handler makes
        # asyncio set the wakeup fd, so that a Ctrl+C arriving just before the loop
        # goes to sleep still wakes it. signal.signal then replaces the handler and
        # keeps that fd: ours also runs while something blocks the event loop, so
        # that a second Ctrl+C always gets through.
        if threading.current_thread() is not threading.main_thread():
            return
        loop = asyncio.get_running_loop()

        def handle(signum: int, frame: FrameType | None) -> None:
            self.count += 1
            if self.count > 1:
                self._versions.kill()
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
        self._versions.cancel()  # first: no run may be sent after this
        self._cancel()

    def _cancel(self) -> None:
        # Once only: to the runner a second cancel means "don't wait for the runs".
        task, self._task = self._task, None
        if task is not None:
            task.cancel()

    async def cancellable(self, work: Coroutine[Any, Any, T]) -> T:
        task = asyncio.create_task(work)
        await asyncio.sleep(0)  # started: the runner can now hand back what it has
        self._task = task
        if self.count:
            self._cancel()
        try:
            return await task
        finally:
            self._task = None


async def _runs(job: Job, versions: Versions, interrupt: _Interrupt, quiet: bool) -> RunResults:
    settings = job.settings

    def start(on_progress: Callable[[int, int], object] | None) -> Coroutine[Any, Any, RunResults]:
        return run_versions(
            job.suite,
            old=versions.version(0),
            new=versions.version(1),
            concurrency=settings.concurrency,
            run_timeout_s=settings.run_timeout_s,
            max_cost_usd=settings.max_cost_usd,
            on_progress=on_progress,
            runs_dir=job.out_dir,
            for_disk=redact_conversation,
        )

    if quiet or not sys.stderr.isatty():
        return await interrupt.cancellable(start(None))
    columns = (
        TextColumn("running"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    # Nothing of ours is redirected: agents print from their own processes.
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


def _shared(job: Job, versions: Versions) -> str | None:
    roots = job.layout.roots
    return None if roots is None else shared_files(roots, versions.modules)


def _show_directories(job: Job) -> None:
    old, new = job.layout.directories
    if old != new:  # so that a wrong guess is visible
        where = f"old starts in {old}, new starts in {new}"
        print(clean(where, None), file=sys.stderr)


async def _load(job: Job, versions: Versions, interrupt: _Interrupt) -> bool:
    """Both agents, checked before the first call costs anything. False after Ctrl+C."""
    try:
        await interrupt.cancellable(versions.load())
    except asyncio.CancelledError:
        if not interrupt.count:
            raise
    finally:
        _show_directories(job)  # only now: a key that loading found is hidden in them
    if interrupt.count:
        return False
    try:
        check_versions(versions.version(0).name, versions.version(1).name)
    except ValueError as exc:
        raise CliError(str(exc)) from None
    if problem := _shared(job, versions):
        raise CliError(problem)
    return True


async def _pipeline(job: Job, quiet: bool, finish: Callable[[Report], None]) -> Report | None:
    """None if Ctrl+C came while the agents were loading: there is nothing to report."""
    settings = job.settings
    async with Versions(
        job.references,
        job.layout.directories,
        concurrency=settings.concurrency,
        run_timeout_s=settings.run_timeout_s,
    ) as versions:
        interrupt = _Interrupt(job, versions, quiet)
        interrupt.install()
        if not await _load(job, versions, interrupt):
            return None
        results = await _runs(job, versions, interrupt, quiet)
        await versions.close()
        # Again, for what was imported during the runs.
        if problem := _shared(job, versions):
            problem = f"{problem}. No verdict is given."
            if not interrupt.count:
                raise CliError(problem)
            print(f"error: {clean(problem, 2000)}", file=sys.stderr)
            return None

    scores = await _scores(job, results, interrupt)
    verdict = decide(
        results,
        scores,
        confidence=settings.confidence,
        margin=settings.margin,
        k=settings.k,
        correction=settings.correction,
    )
    old_dir, new_dir = map(str, job.layout.directories)
    report = build_report(
        suite=job.suite,
        results=results,
        scores=scores,
        verdict=verdict,
        diffs=diff_paths(results),
        settings=settings.model_copy(update={"old_dir": old_dir, "new_dir": new_dir}),
        run_dir=str(Path(settings.out_dir) / results.run_id),
        judge_calls=job.judge.calls if job.judge else 0,
        interrupted=interrupt.count > 0,
    )
    save_report(report, job.out_dir / results.run_id)
    finish(report)
    return report


def execute(job: Job, *, quiet: bool, finish: Callable[[Report], None]) -> int:
    """Run the job, save its report, hand it to `finish` and return the exit code."""
    previous = signal.getsignal(signal.SIGINT)
    try:
        report = asyncio.run(_pipeline(job, quiet, finish))
    finally:
        # Restored only now: a second Ctrl+C must work while asyncio shuts down.
        if previous is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, previous)
    if report is None:
        raise KeyboardInterrupt
    return report.exit_code
