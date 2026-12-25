import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agenttrial import Conversation, JudgeResult, RunResults, ScoreReport, TestSuite, score_results


def run(index: int = 0, *, text: str = "ok", args: dict[str, Any] | None = None) -> Conversation:
    calls = [] if args is None else [{"name": "pay", "args": args}]
    return Conversation.model_validate(
        {
            "id": f"c{index}",
            "agent_version": "v1",
            "test_id": "t",
            "run_index": index,
            "turns": [{"role": "agent", "text": text, "tool_calls": calls}],
            "outcome": {"ended_by": "agent"},
        }
    )


async def score(runs: list[Conversation], cache: Path, grader: Any, **test: Any) -> ScoreReport:
    suite = TestSuite.model_validate(
        {"suite": "s", "tests": [{"id": "t", "input": "hi", "judge": "polite", **test}]}
    )
    now = datetime.now(UTC)
    results = RunResults.model_validate(
        {
            "run_id": "r",
            "started_at": now,
            "finished_at": now,
            "old_version": "v1",
            "new_version": "v2",
            "tests": {"t": {"test_id": "t", "old": runs, "new": []}},
            "total_cost_usd": 0,
            "stopped_reason": None,
        }
    )
    work = score_results(results, suite, judge=grader, cache_dir=cache)
    return await asyncio.wait_for(work, 20)


class FakeJudge:
    identity: Any = "fake"

    def __init__(self, answer: Callable[[int], Any] | None = None) -> None:
        self.answer = answer
        self.calls = 0

    async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
        self.calls += 1
        number = self.calls
        await asyncio.sleep(0)
        if self.answer is not None:
            return self.answer(number)
        return JudgeResult(passed=True, reason="fine")


@pytest.mark.parametrize("rubric", ["", " \n\t"])
async def test_a_blank_rubric_is_no_judge(rubric: str, tmp_path: Path):
    judge = FakeJudge()
    for given in (judge, None):
        [result] = (await score([run()], tmp_path, given, judge=rubric)).tests["t"].old
        assert (result.status, result.checks, result.judge) == ("pass", [], None)
    assert judge.calls == 0


@pytest.mark.parametrize("identity", [None, "", 7, b"fake"])
async def test_an_identity_that_is_not_a_name_is_none(identity: Any, tmp_path: Path):
    judge = FakeJudge()
    judge.identity = identity
    report = await score([run(0), run(1)], tmp_path, judge)
    assert (report.judge_calls, report.judge_cache_hits) == (2, 0)
    assert list(tmp_path.iterdir()) == []


async def test_args_are_compared_with_python_equality(tmp_path: Path):
    expect = {"args": {"pay": {"a": 1, "b": 1.0}}}
    report = await score([run(args={"a": True, "b": 1})], tmp_path, None, expect=expect)
    assert report.tests["t"].old[0].checks[0].passed


async def test_a_cancelled_error_of_the_judge_is_an_error_of_that_run(tmp_path: Path):
    def answer(number: int) -> JudgeResult:
        if number == 1:
            raise asyncio.CancelledError
        return JudgeResult(passed=True, reason="fine")

    report = await score([run(0), run(1, text="other")], tmp_path, FakeJudge(answer))
    first, second = report.tests["t"].old
    assert (first.status, second.status) == ("error", "pass")
    assert first.error is not None
    assert first.error.startswith("judge: CancelledError")


async def test_after_a_failed_shared_call_each_waiting_run_asks_for_itself(tmp_path: Path):
    active: list[int] = []
    peak: list[int] = []

    class Flaky(FakeJudge):
        async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
            self.calls += 1
            number = self.calls
            active.append(number)
            peak.append(len(active))
            await asyncio.sleep(0.01)
            active.remove(number)
            if number == 1:
                raise RuntimeError("overloaded")
            return JudgeResult(passed=True, reason="fine")

    report = await score([run(i) for i in range(4)], tmp_path, Flaky())
    assert [s.status for s in report.tests["t"].old] == ["error", "pass", "pass", "pass"]
    assert (report.judge_calls, report.judge_cache_hits) == (4, 0)
    assert max(peak) == 3  # not one after another


async def test_waiting_for_an_identical_run_takes_no_slot(tmp_path: Path):
    both = asyncio.Event()
    asked: list[str] = []

    class Together(FakeJudge):
        async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
            asked.append(conversation.turns[0].text)
            if len(asked) == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 5)
            return JudgeResult(passed=True, reason="fine")

    suite_runs = [run(0), run(1), run(2), run(3, text="other")]
    report = await score(suite_runs, tmp_path, Together())  # 5 slots
    assert sorted(asked) == ["ok", "other"]
    assert (report.judge_calls, report.judge_cache_hits) == (2, 2)


async def test_an_unwritable_cache_still_makes_one_call(tmp_path: Path):
    (tmp_path / "file").write_text("", encoding="utf-8")
    judge = FakeJudge()
    report = await score([run(0), run(1)], tmp_path / "file", judge)
    assert (judge.calls, report.judge_cache_hits) == (1, 1)


async def test_a_failed_write_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)
    report = await score([run()], tmp_path, FakeJudge())
    assert report.tests["t"].old[0].status == "pass"
    assert list((tmp_path / "judge").iterdir()) == []


async def test_a_value_that_is_not_json_is_judged_but_not_cached(tmp_path: Path):
    judge = FakeJudge()
    report = await score([run(args={"tags": {"a"}})], tmp_path, judge)
    assert report.tests["t"].old[0].status == "pass"
    assert list(tmp_path.iterdir()) == []


async def test_a_lone_surrogate_in_the_reason_is_replaced(tmp_path: Path):
    judge = FakeJudge(lambda _: JudgeResult(passed=True, reason="a \ud800 b"))
    report = await score([run()], tmp_path, judge)
    assert ScoreReport.model_validate_json(report.model_dump_json()) == report
