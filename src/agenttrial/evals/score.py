"""Score every run of a suite (spec 005, rules 6 to 10 and 14).

Nothing from a conversation is logged here: it may hold secrets.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agenttrial.adapters.recorder import clean_text, describe_error
from agenttrial.evals.judge import Judge, JudgeCache
from agenttrial.evals.models import CheckResult, JudgeResult, RunScore, ScoreReport, TestScores
from agenttrial.evals.rules import run_checks
from agenttrial.format import Conversation
from agenttrial.runner import RunResults
from agenttrial.suite import TestCase, TestSuite


async def score_results(
    results: RunResults,
    suite: TestSuite,
    *,
    judge: Judge | None = None,
    concurrency: int = 5,
    cache_dir: str | Path = ".agenttrial/cache",
) -> ScoreReport:
    """Give every run a pass, a fail or an error, with the reasons.

    Each test's `expect` rules are checked, and `judge` (if given) grades the runs of
    tests that have a rubric, at most `concurrency` of them at once. Its answers are
    kept in `cache_dir` if it has an `identity`.
    """
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
        raise ValueError("concurrency must be an int of at least 1")
    if judge is not None and not callable(getattr(judge, "grade", None)):
        raise TypeError("judge needs an async grade(rubric, conversation) method")
    cases = {case.id: case for case in suite.tests}
    unknown = [test_id for test_id in results.tests if test_id not in cases]
    if unknown:
        raise ValueError(f"results for tests that are not in the suite: {', '.join(unknown)}")

    scorer = _Scorer(judge, concurrency, JudgeCache(cache_dir))
    async with asyncio.TaskGroup() as group:
        tasks = {
            test_id: [
                [
                    group.create_task(scorer.score(cases[test_id], run))
                    for run in sorted(side, key=lambda c: c.run_index or 0)
                ]
                for side in (runs.old, runs.new)
            ]
            for test_id, runs in results.tests.items()
        }
    return ScoreReport(
        tests={
            test_id: TestScores(
                test_id=test_id,
                old=[task.result() for task in old],
                new=[task.result() for task in new],
            )
            for test_id, (old, new) in tasks.items()
        },
        judge_calls=scorer.calls,
        judge_cache_hits=scorer.hits,
    )


def _identity(judge: Judge | None) -> str | None:
    try:
        identity = getattr(judge, "identity", None)
    except Exception:
        return None
    return identity if isinstance(identity, str) and identity else None


class _Scorer:
    """One `score_results` call: its judge, and what the judge has answered."""

    def __init__(self, judge: Judge | None, concurrency: int, cache: JudgeCache) -> None:
        self._judge = judge
        self._identity = _identity(judge)
        self._slots = asyncio.Semaphore(concurrency)
        self._cache = cache
        # By cache key: the answer for the first run with that input, or None if it
        # failed. Identical runs wait for it, even if the cache can't be written.
        self._first: dict[str, asyncio.Future[JudgeResult | None]] = {}
        self.calls = 0
        self.hits = 0

    async def score(self, case: TestCase, conversation: Conversation) -> RunScore:
        checks: list[CheckResult] = []
        verdict: JudgeResult | None = None
        error: str | None = None
        if conversation.errored:  # nothing to grade
            error = conversation.outcome.error
        else:
            checks = run_checks(case.expect, conversation)
            rubric = case.judge
            if rubric is not None and rubric.strip():
                if self._judge is None:
                    skipped = "skipped: no judge configured"
                    checks.append(CheckResult(name="judge", passed=True, detail=skipped))
                else:
                    answer = await self._answer(rubric, conversation)
                    if isinstance(answer, JudgeResult):
                        verdict = answer
                    else:
                        error = answer
        # A failed check decides alone: a judge outage must not turn failures into errors.
        failed = not all(check.passed for check in checks)
        if not failed and error is not None:
            status = "error"
        elif failed or (verdict is not None and not verdict.passed):
            status = "fail"
        else:
            status = "pass"
        return RunScore(
            test_id=case.id,
            version=conversation.agent_version,
            run_index=conversation.run_index or 0,
            status=status,
            checks=checks,
            judge=verdict,
            error=error,
        )

    async def _answer(self, rubric: str, conversation: Conversation) -> JudgeResult | str:
        """The judge's verdict, from the cache if possible. A str says what went wrong."""
        key = None
        if self._identity is not None:
            key = self._cache.key(self._identity, rubric, conversation)
        if key is None:
            return await self._ask(rubric, conversation)

        first = self._first.get(key)
        if first is None:
            first = self._first[key] = asyncio.get_running_loop().create_future()
            answer: JudgeResult | str | None = None
            try:
                answer = self._cache.read(key)
                if answer is not None:
                    self.hits += 1
                else:
                    answer = await self._ask(rubric, conversation, key)
                return answer
            finally:
                first.set_result(answer if isinstance(answer, JudgeResult) else None)

        # Waiting here takes no slot. `wait` doesn't cancel `first` if we are cancelled.
        await asyncio.wait([first])
        shared = first.result()
        if shared is None:  # errors aren't shared: ask for this run too
            return await self._ask(rubric, conversation, key)
        self.hits += 1
        return shared

    async def _ask(
        self, rubric: str, conversation: Conversation, key: str | None = None
    ) -> JudgeResult | str:
        """One call to the judge. A good answer is cached under `key`."""
        assert self._judge is not None
        async with self._slots:
            self.calls += 1
            try:
                answer = await self._judge.grade(rubric, conversation)
                if not isinstance(answer, JudgeResult):
                    return f"judge: returned {type(answer).__name__} instead of JudgeResult"
                # A plain copy: no extra fields of a subclass, and text that JSON can hold.
                result = JudgeResult(passed=answer.passed, reason=clean_text(answer.reason))
            except asyncio.CancelledError as exc:
                task = asyncio.current_task()
                if task is None or task.cancelling():
                    raise  # we are being cancelled
                return f"judge: {describe_error(exc)}"  # the judge's own doing
            except Exception as exc:
                return f"judge: {describe_error(exc)}"
        if key is not None:
            self._cache.write(key, result)
        return result
