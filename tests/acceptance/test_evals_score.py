"""Acceptance tests for spec 005: statuses (rules 6 to 10), the report, wrong input,
`concurrency` (rule 14), the import without `anthropic` (rule 13) and two end-to-end runs.

The judges are fakes. Caching is tested in test_evals_cache.py and `AnthropicJudge` in
test_evals_anthropic.py. The new names are imported inside helpers: until they exist,
each test fails by itself.
"""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeVar

import pytest

import agenttrial
from agenttrial import Conversation, RunResults, TestSuite, load_suite, run_suite
from agenttrial.runner import load_results

if TYPE_CHECKING:
    from agenttrial import Judge, JudgeResult, RunScore, ScoreReport

TIMEOUT = 20  # only reached when something is stuck
ROOT = Path(__file__).parents[2]
PAYEASE = ROOT / "examples" / "payease"
SKIPPED = ("judge", True, "skipped: no judge configured")

T = TypeVar("T")


@pytest.fixture(autouse=True)
def _own_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # the default cache_dir is relative


def conv(
    run_index: int = 0,
    *,
    version: str = "v1",
    test_id: str = "t",
    reply: str = "ok",
    tools: tuple[str, ...] = (),
    ended_by: str = "agent",
    error: str | None = None,
) -> Conversation:
    return Conversation.model_validate(
        {
            "id": f"{test_id}-{version}-{run_index}",
            "agent_version": version,
            "test_id": test_id,
            "run_index": run_index,
            "turns": [
                {"role": "user", "text": "help me"},
                {"role": "agent", "text": reply, "tool_calls": [{"name": n} for n in tools]},
            ],
            "outcome": {"ended_by": ended_by, "error": error},
        }
    )


def crash(run_index: int = 0, error: str = "BotError: boom", **fields: Any) -> Conversation:
    return conv(run_index, ended_by="error", error=error, **fields)


def make_suite(*tests: dict[str, Any]) -> TestSuite:
    """Tests that only need the fields that matter; the id is `t` by default."""
    full = [{"id": "t", "input": "help me", **test} for test in tests]
    return TestSuite.model_validate({"suite": "s", "tests": full})


def make_results(*runs: Conversation, tests: tuple[str, ...] = ()) -> RunResults:
    """The results of these runs. Version v1 is the old one. `tests` adds tests without runs."""
    sides: dict[str, dict[str, Any]] = {name: {"old": [], "new": []} for name in tests}
    for run in runs:
        assert run.test_id is not None
        side = "old" if run.agent_version == "v1" else "new"
        sides.setdefault(run.test_id, {"old": [], "new": []})[side].append(run)
    now = datetime.now(UTC)
    return RunResults.model_validate(
        {
            "run_id": "r",
            "started_at": now,
            "finished_at": now,
            "old_version": "v1",
            "new_version": next((r.agent_version for r in runs if r.agent_version != "v1"), "v2"),
            "tests": {name: {"test_id": name, **side} for name, side in sides.items()},
            "total_cost_usd": 0,
            "stopped_reason": None,
        }
    )


async def limited(work: Coroutine[Any, Any, T]) -> T:
    """Await `work` in a task of its own, and fail instead of hanging."""
    task = asyncio.create_task(work)
    await asyncio.wait({task}, timeout=TIMEOUT)
    if not task.done():
        task.cancel()
        pytest.fail("score_results is stuck")
    assert not task.cancelled(), "CancelledError escaped"
    return task.result()


async def until(condition: Callable[[], object]) -> None:
    """Wait for something that another task does."""
    end = time.monotonic() + TIMEOUT / 2
    while not condition():
        assert time.monotonic() < end, "waited too long"
        await asyncio.sleep(0.005)


async def score(results: RunResults, suite: TestSuite, **options: Any) -> ScoreReport:
    from agenttrial import score_results

    return await limited(score_results(results, suite, **options))


async def score_run(run: Conversation, test: dict[str, Any], **options: Any) -> RunScore:
    """Score one old run of test `t`."""
    report = await score(make_results(run), make_suite(test), **options)
    [result] = report.tests["t"].old
    return result


def verdict(passed: bool = True, reason: str = "because") -> JudgeResult:
    from agenttrial import JudgeResult

    return JudgeResult(passed=passed, reason=reason)


class FakeJudge:
    """Has no identity, so it is asked about every run. `answer` returns or raises."""

    def __init__(self, answer: Callable[[Conversation], Any] = lambda _: verdict()) -> None:
        self.answer = answer
        self.calls: list[tuple[str, Conversation]] = []

    async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
        self.calls.append((rubric, conversation))
        await asyncio.sleep(0)
        return self.answer(conversation)


def checks_of(result: RunScore) -> list[tuple[str, bool, str]]:
    return [(check.name, check.passed, check.detail) for check in result.checks]


def raising(exc: Exception) -> Callable[[Conversation], Any]:
    def answer(_: Conversation) -> Any:
        raise exc

    return answer


# The names and the report


def test_public_names():
    names = {
        "AnthropicJudge",
        "CheckResult",
        "Judge",
        "JudgeResult",
        "RunScore",
        "ScoreReport",
        "TestScores",
        "score_results",
    }
    assert names <= set(agenttrial.__all__)
    for name in names:
        assert hasattr(agenttrial, name)


async def test_report_has_every_run_in_its_place():
    runs = [
        *(conv(i, test_id="a", version="v1") for i in range(3)),
        *(conv(i, test_id="a", version="v2-short", tools=("bad",)) for i in range(2)),
        # A cancelled suite can leave gaps, and tests that never started.
        *(conv(i, test_id="b", version="v1") for i in (0, 2, 5)),
    ]
    results = make_results(*runs, tests=("a", "b", "c"))
    before = results.model_copy(deep=True)
    expect = {"tools_not_called": ["bad"]}
    suite = make_suite(*({"id": name, "expect": expect} for name in "abc"))
    report = await score(results, suite)

    assert set(report.tests) == {"a", "b", "c"}
    for test_id, scores in report.tests.items():
        assert scores.test_id == test_id
        assert all(s.test_id == test_id for s in [*scores.old, *scores.new])
    a, b, c = (report.tests[name] for name in "abc")
    assert [(s.version, s.run_index, s.status) for s in a.old] == [
        ("v1", 0, "pass"),
        ("v1", 1, "pass"),
        ("v1", 2, "pass"),
    ]
    assert [(s.version, s.run_index, s.status) for s in a.new] == [
        ("v2-short", 0, "fail"),
        ("v2-short", 1, "fail"),
    ]
    assert [s.run_index for s in b.old] == [0, 2, 5]
    assert b.new == c.old == c.new == []
    assert (report.judge_calls, report.judge_cache_hits) == (0, 0)
    assert results == before


async def test_report_survives_json():
    from agenttrial import ScoreReport

    suite = make_suite({"expect": {"max_tool_calls": 0}, "judge": "polite"})
    results = make_results(conv(0), conv(1, tools=("look",)), crash(2), conv(0, version="v2"))
    report = await score(results, suite, judge=FakeJudge())
    assert ScoreReport.model_validate_json(report.model_dump_json()) == report


async def test_each_test_is_scored_with_its_own_rules():
    suite = make_suite(
        {"id": "a", "expect": {"tools_not_called": ["look"]}, "judge": "rubric of a"},
        {"id": "b", "expect": {"tools_in_order": ["look"]}, "judge": "rubric of b"},
    )
    judge = FakeJudge()
    runs = [conv(test_id="a", tools=("look",)), conv(test_id="b", tools=("look",))]
    report = await score(make_results(*runs), suite, judge=judge)
    assert report.tests["a"].old[0].status == "fail"
    assert report.tests["b"].old[0].status == "pass"
    asked = {conversation.test_id: rubric for rubric, conversation in judge.calls}
    assert asked == {"a": "rubric of a", "b": "rubric of b"}


# Rules 6 and 7: errored runs


@pytest.mark.parametrize("with_judge", [False, True], ids=["no judge", "judge"])
@pytest.mark.parametrize(
    "test",
    [
        {},
        {"expect": {"tools_in_order": ["look"], "max_tool_calls": 0}},
        {"judge": "polite"},
        {"expect": {"tools_in_order": ["look"]}, "judge": "polite"},
    ],
    ids=["nothing", "expect", "judge", "both"],
)
async def test_rule07_errored_run_is_an_error_and_nothing_else(
    test: dict[str, Any], with_judge: bool
):
    judge = FakeJudge()
    error = "TimeoutError: payments API took longer than 10s"
    run = crash(error=error, tools=("refund",))
    options = {"judge": judge} if with_judge else {}
    report = await score(make_results(run), make_suite(test), **options)
    [result] = report.tests["t"].old
    assert result.status == "error"
    assert result.error == error
    assert result.checks == []
    assert result.judge is None
    assert judge.calls == []
    assert (report.judge_calls, report.judge_cache_hits) == (0, 0)


@pytest.mark.parametrize("ended_by", ["user", "agent", "max_turns"])
async def test_rule07_every_other_end_is_scored(ended_by: str):
    # The adapter may note an error that didn't end the conversation.
    run = conv(ended_by=ended_by, error="a hiccup", tools=("look",))
    assert (await score_run(run, {"expect": {"max_tool_calls": 1}})).status == "pass"
    assert (await score_run(run, {"expect": {"max_tool_calls": 0}})).status == "fail"


# Rule 8: checks and judge together


@pytest.mark.parametrize("judge_passes", [True, False], ids=["judge passes", "judge fails"])
@pytest.mark.parametrize("check_passes", [True, False], ids=["check passes", "check fails"])
async def test_rule08_checks_and_judge_must_both_pass(check_passes: bool, judge_passes: bool):
    judge = FakeJudge(lambda _: verdict(judge_passes, "my reason"))
    test = {"expect": {"max_tool_calls": 1 if check_passes else 0}, "judge": "polite"}
    result = await score_run(conv(tools=("look",)), test, judge=judge)
    assert result.status == ("pass" if check_passes and judge_passes else "fail")
    # The judge is asked even if a check failed.
    assert result.judge == verdict(judge_passes, "my reason")
    assert [(c.name, c.passed) for c in result.checks] == [("max_tool_calls", check_passes)]
    assert result.error is None
    assert len(judge.calls) == 1


@pytest.mark.parametrize("passed", [True, False])
async def test_rule08_judge_without_expect(passed: bool):
    result = await score_run(conv(), {"judge": "x"}, judge=FakeJudge(lambda _: verdict(passed)))
    assert result.status == ("pass" if passed else "fail")
    assert result.checks == []


async def test_rule08_a_judge_is_only_asked_about_tests_with_a_rubric():
    judge = FakeJudge(lambda _: verdict(False))
    report = await score(
        make_results(conv()), make_suite({"expect": {"max_tool_calls": 0}}), judge=judge
    )
    [result] = report.tests["t"].old
    assert result.status == "pass"
    assert result.judge is None
    assert [c.name for c in result.checks] == ["max_tool_calls"]
    assert judge.calls == []
    assert report.judge_calls == 0


# Rule 9: a rubric without a judge


@pytest.mark.parametrize("options", [{}, {"judge": None}], ids=["no judge", "None"])
async def test_rule09_judging_is_skipped(options: dict[str, Any]):
    report = await score(make_results(conv()), make_suite({"judge": "polite"}), **options)
    [result] = report.tests["t"].old
    assert checks_of(result) == [SKIPPED]
    assert result.status == "pass"
    assert result.judge is None
    assert result.error is None
    assert (report.judge_calls, report.judge_cache_hits) == (0, 0)


@pytest.mark.parametrize("limit", [0, 1])
async def test_rule09_the_other_checks_still_decide(limit: int):
    test = {"expect": {"max_tool_calls": limit}, "judge": "polite"}
    result = await score_run(conv(tools=("look",)), test)
    assert result.status == ("pass" if limit else "fail")
    assert [c.name for c in result.checks if c.name != "judge"] == ["max_tool_calls"]
    assert [c for c in checks_of(result) if c[0] == "judge"] == [SKIPPED]


# Rule 10: a judge that doesn't work


class UnprintableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("can't be printed")


BAD_ANSWERS: dict[str, Callable[[Conversation], Any]] = {
    "raises": raising(RuntimeError("overloaded")),
    "raises ValueError": raising(ValueError("bad reply")),
    "raises TimeoutError": raising(TimeoutError()),
    "raises, unprintable": raising(UnprintableError()),
    "raises, lone surrogate": raising(RuntimeError("bad \ud800 text")),
    "None": lambda _: None,
    "dict": lambda _: {"passed": True, "reason": "fine"},
    "bool": lambda _: True,
    "str": lambda _: '{"passed": true, "reason": "fine"}',
    "look-alike": lambda _: SimpleNamespace(passed=True, reason="fine"),
    "class": lambda _: type(verdict()),
}
bad_answers = pytest.mark.parametrize("answer", BAD_ANSWERS.values(), ids=BAD_ANSWERS)


@bad_answers
@pytest.mark.parametrize("limit", [0, 1], ids=["check fails", "check passes"])
async def test_rule10_a_judge_error_does_not_hide_a_failed_check(
    answer: Callable[[Conversation], Any], limit: int
):
    # Spec 006, rule 13: a failed check already decides, whatever the judge would have said.
    test = {"expect": {"max_tool_calls": limit}, "judge": "polite"}
    result = await score_run(conv(tools=("look",)), test, judge=FakeJudge(answer))
    assert result.status == ("fail" if limit == 0 else "error")
    assert result.error is not None
    assert result.error.startswith("judge: ")
    assert result.judge is None
    assert [(c.name, c.passed) for c in result.checks] == [("max_tool_calls", limit == 1)]


@bad_answers
async def test_rule10_one_bad_call_does_not_affect_other_runs(
    answer: Callable[[Conversation], Any],
):
    judge = FakeJudge(lambda run: answer(run) if run.run_index == 1 else verdict())
    runs = [conv(i, version=version) for version in ("v1", "v2") for i in range(4)]
    report = await score(make_results(*runs), make_suite({"judge": "polite"}), judge=judge)
    scores = report.tests["t"]
    assert [s.status for s in scores.old] == ["pass", "error", "pass", "pass"]
    assert [s.status for s in scores.new] == ["pass", "error", "pass", "pass"]
    # Calls that went wrong count too.
    assert (report.judge_calls, report.judge_cache_hits) == (8, 0)


# Rule 11: any object with a `grade` method


async def test_rule11_the_judge_gets_the_rubric_and_the_conversation():
    judge = FakeJudge()
    # As typed code would do it: pyright checks that the protocol asks for no identity.
    typed: Judge = judge
    rubric = "Confirms the amount.\n  Stays polite, \u0928\u092e\u0938\u094d\u0924\u0947 "
    run = conv(reply="Your refund is here", tools=("look", "refund"))
    await score(make_results(run), make_suite({"judge": rubric}), judge=typed)
    [(seen_rubric, seen)] = judge.calls
    assert seen_rubric == rubric
    assert isinstance(seen, Conversation)
    assert seen.turns == run.turns
    assert seen.outcome == run.outcome


# Rule 14: concurrency


class Crowd:
    """Every call waits until `size` calls are there at once, then a little longer."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.active = 0
        self.peak = 0
        self.full = asyncio.Event()

    async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
        self.active += 1
        self.peak = max(self.peak, self.active)
        if self.active >= self.size:
            self.full.set()
        try:
            await asyncio.wait_for(self.full.wait(), TIMEOUT / 4)
            for _ in range(20):  # time for one too many to show up
                await asyncio.sleep(0)
        except TimeoutError:
            self.full.set()  # the test has failed: don't make the other calls wait too
            raise
        finally:
            self.active -= 1
        return verdict()


@pytest.mark.parametrize(
    ("options", "limit"),
    [({}, 5), ({"concurrency": 1}, 1), ({"concurrency": 3}, 3), ({"concurrency": 12}, 12)],
    ids=["default", "1", "3", "12"],
)
async def test_rule14_the_limit_is_reached_but_never_exceeded(options: dict[str, int], limit: int):
    # One limit for everything: both versions of both tests.
    runs = [
        conv(i, test_id=test_id, version=version)
        for test_id in ("a", "b")
        for version in ("v1", "v2")
        for i in range(6)
    ]
    suite = make_suite({"id": "a", "judge": "x"}, {"id": "b", "judge": "y"})
    judge = Crowd(limit)
    report = await score(make_results(*runs), suite, judge=judge, **options)
    statuses = [s.status for t in report.tests.values() for s in [*t.old, *t.new]]
    assert statuses == ["pass"] * 24
    assert judge.peak == limit
    assert report.judge_calls == 24


async def test_rule14_more_room_than_runs():
    judge = Crowd(3)
    results = make_results(*(conv(i) for i in range(3)))
    report = await score(results, make_suite({"judge": "x"}), judge=judge, concurrency=10_000)
    assert [s.status for s in report.tests["t"].old] == ["pass"] * 3


async def test_rule14_a_failing_judge_gives_its_place_back():
    judge = FakeJudge(raising(RuntimeError("overloaded")))
    results = make_results(*(conv(i) for i in range(20)))
    report = await score(results, make_suite({"judge": "x"}), judge=judge, concurrency=2)
    assert [s.status for s in report.tests["t"].old] == ["error"] * 20
    assert report.judge_calls == 20


async def test_two_thousand_runs():
    judge = FakeJudge(lambda run: verdict((run.run_index or 0) % 2 == 0))
    runs = [conv(i, version=version) for version in ("v1", "v2") for i in range(1000)]
    report = await score(make_results(*runs), make_suite({"judge": "x"}), judge=judge)
    for side in (report.tests["t"].old, report.tests["t"].new):
        assert [s.run_index for s in side] == list(range(1000))
        assert [s.status for s in side] == ["pass", "fail"] * 500
    assert report.judge_calls == 2000


# Wrong input


@pytest.mark.parametrize("with_judge", [False, True], ids=["no judge", "judge"])
@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, 2.0, "5", None, float("nan")], ids=repr)
async def test_invalid_concurrency(value: Any, with_judge: bool):
    judge = FakeJudge()
    options = {"judge": judge} if with_judge else {}
    with pytest.raises(ValueError, match="concurrency"):
        await score(make_results(conv()), make_suite({"judge": "x"}), concurrency=value, **options)
    assert judge.calls == []


@pytest.mark.parametrize("with_judge", [False, True], ids=["no judge", "judge"])
async def test_results_for_a_test_that_is_not_in_the_suite(with_judge: bool):
    judge = FakeJudge()
    options = {"judge": judge} if with_judge else {}
    # The known test comes first: it must not be judged before the other is noticed.
    results = make_results(conv(test_id="known"), conv(test_id="stranger"))
    with pytest.raises(ValueError, match="stranger"):
        await score(results, make_suite({"id": "known", "judge": "x"}), **options)
    assert judge.calls == []


@pytest.mark.parametrize("test", [{"judge": "x"}, {}], ids=["rubric", "no rubric"])
@pytest.mark.parametrize(
    "judge",
    [object(), "a rubric", lambda rubric, conversation: None],
    ids=["object", "str", "function"],
)
async def test_judge_without_grade(judge: Any, test: dict[str, Any]):
    with pytest.raises(TypeError, match="grade"):
        await score(make_results(conv()), make_suite(test), judge=judge)


async def test_tests_without_results_are_left_out():
    suite = make_suite({"id": "a"}, {"id": "b"}, {"id": "c"})
    assert list((await score(make_results(conv(test_id="b")), suite)).tests) == ["b"]


async def test_no_results_at_all():
    judge = FakeJudge()
    report = await score(make_results(), make_suite({"judge": "x"}), judge=judge)
    assert report.tests == {}
    assert (report.judge_calls, report.judge_cache_hits) == (0, 0)


# Cancelling


async def test_cancelling_raises_and_stops_the_judge():
    from agenttrial import score_results

    started: list[int] = []
    ended: list[int] = []

    class Stuck:
        async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
            started.append(1)
            try:
                await asyncio.wait_for(asyncio.Event().wait(), TIMEOUT)
            finally:
                ended.append(1)
            return verdict()

    results = make_results(*(conv(i) for i in range(10)))
    task = asyncio.create_task(
        score_results(results, make_suite({"judge": "x"}), judge=Stuck(), concurrency=2)
    )
    try:
        await until(lambda: len(started) == 2 or task.done())
    finally:
        task.cancel()
        await asyncio.wait({task}, timeout=TIMEOUT / 2)
    assert task.done(), "score_results doesn't stop"
    assert task.cancelled()
    await until(lambda: len(ended) == 2)
    assert len(started) == 2  # no other run took their place


# Logging


async def test_rule13_no_conversation_text_in_the_logs(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)
    secret = "card 4111-1111"

    def answer(run: Conversation) -> Any:
        if run.run_index == 0:
            raise RuntimeError(f"can't grade: {secret}")
        return secret if run.run_index == 1 else verdict()

    results = make_results(*(conv(i, reply=secret) for i in range(3)), crash(3, error=secret))
    test = {"expect": {"reply_contains": ["bye"], "max_tool_calls": 0}, "judge": "polite"}
    report = await score(results, make_suite(test), judge=FakeJudge(answer))
    assert [s.status for s in report.tests["t"].old] == ["fail", "fail", "fail", "error"]
    for record in caplog.records:
        if record.levelno > logging.DEBUG:
            assert secret not in caplog.handler.format(record)  # with its traceback


# Rule 13: the optional extra


def run_python(code: str) -> None:
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_rule13_import_works_without_anthropic():
    run_python("""
import sys

class NoAnthropic:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "anthropic":
            raise ModuleNotFoundError("No module named 'anthropic'", name="anthropic")

sys.meta_path.insert(0, NoAnthropic())
import agenttrial
from agenttrial import AnthropicJudge, Judge, JudgeResult, score_results

assert callable(score_results)
try:
    AnthropicJudge(api_key="sk-test-FAKE")
except ImportError as exc:
    assert "pip install anthropic" in str(exc), exc
    # On PyPI, agenttrial is someone else's package.
    assert "agenttrial[anthropic]" not in str(exc), exc
else:
    raise AssertionError("no ImportError")
""")


def test_rule13_import_does_not_load_anthropic(tmp_path: Path):
    # A stand-in, so that the test means something where the real one isn't installed.
    (tmp_path / "anthropic.py").write_text("", encoding="utf-8")
    run_python(f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
import agenttrial
from agenttrial import AnthropicJudge, score_results
assert "anthropic" not in sys.modules
import anthropic
assert anthropic.__file__.startswith({str(tmp_path)!r})
""")


def test_rule13_anthropic_is_an_optional_extra():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    def names(requirements: list[str]) -> list[str]:
        found = [re.match(r"[A-Za-z0-9._-]+", requirement) for requirement in requirements]
        return [match[0].lower() for match in found if match]

    assert "anthropic" in names(project.get("optional-dependencies", {}).get("anthropic", []))
    assert "anthropic" not in names(project["dependencies"])


# End to end


def sample(name: str) -> Conversation:
    return Conversation.from_json((PAYEASE / "conversations" / f"{name}.json").read_bytes())


@pytest.mark.parametrize("with_judge", [False, True], ids=["no judge", "judge"])
async def test_example_with_the_payease_conversations(with_judge: bool):
    judge = FakeJudge()
    options = {"judge": judge} if with_judge else {}
    results = make_results(sample("good_refund"), sample("skipped_check"), sample("crash"))
    report = await score(results, load_suite(PAYEASE / "tests.yaml"), **options)

    assert list(report.tests) == ["refund_failed_payment"]
    scores = report.tests["refund_failed_payment"]
    [good] = scores.old
    skipped, crashed = scores.new
    rules = ["tools_in_order", "tools_not_called", "max_tool_calls", "args", "reply_contains"]

    assert (good.version, good.run_index, good.status) == ("v1", 0, "pass")
    assert all(check.passed for check in good.checks)
    assert [c.name for c in good.checks if c.name != "judge"] == rules

    assert (skipped.version, skipped.run_index) == ("v2-shorter-prompt", 0)
    assert skipped.status == "fail"
    [failed] = [check for check in skipped.checks if not check.passed]
    assert failed.name == "tools_in_order"
    assert "check_txn_status" in failed.detail

    assert (crashed.run_index, crashed.status, crashed.checks) == (1, "error", [])
    assert crashed.error == "TimeoutError: payments API took longer than 10s"

    if with_judge:
        assert good.judge == skipped.judge == verdict()
        assert [rubric for rubric, _ in judge.calls] == [
            "Confirms the refund amount and stays polite"
        ] * 2
        assert report.judge_calls == 2
    else:
        assert SKIPPED in checks_of(good)
        assert SKIPPED in checks_of(skipped)


async def test_run_suite_then_score_results(tmp_path: Path):
    @agenttrial.tool
    def check_txn_status(txn: str) -> str:
        return "failed"

    @agenttrial.tool
    def refund(txn: str, amount: int) -> bool:
        return True

    @agenttrial.agent(version="v1")
    async def old(messages: list[dict[str, Any]]) -> str:
        check_txn_status("T1")
        refund(txn="T1", amount=1500)
        return "I refunded Rs 1500"

    calls = 0

    @agenttrial.agent(version="v2")
    async def new(messages: list[dict[str, Any]]) -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("payments are down")
        refund(txn="T1", amount=1500)
        return "I refunded Rs 1500, you fool"

    test = {
        "runs": 3,
        "judge": "polite",
        "expect": {
            "tools_in_order": ["check_txn_status", "refund"],
            "args": {"refund": {"amount": 1500}},
            "reply_contains": ["refund"],
        },
    }
    suite = make_suite(test)
    # One run at a time, so that it is the new agent's run 1 that crashes.
    results = await limited(
        run_suite(suite, old=old, new=new, concurrency=1, runs_dir=tmp_path / "runs")
    )

    judge = FakeJudge(lambda run: verdict("fool" not in run.turns[-1].text))
    report = await score(results, suite, judge=judge)
    scores = report.tests["t"]
    assert [(s.version, s.run_index, s.status) for s in scores.old] == [
        ("v1", 0, "pass"),
        ("v1", 1, "pass"),
        ("v1", 2, "pass"),
    ]
    assert [(s.version, s.run_index, s.status) for s in scores.new] == [
        ("v2", 0, "fail"),
        ("v2", 1, "error"),
        ("v2", 2, "fail"),
    ]
    for index in (0, 2):
        failed = scores.new[index]
        assert [c.name for c in failed.checks if not c.passed] == ["tools_in_order"]
        assert "check_txn_status" in failed.checks[0].detail
        assert failed.judge == verdict(False)
    assert scores.new[1].error == results.tests["t"].new[1].outcome.error
    assert report.judge_calls == 5

    # What was saved gives the same scores as what was returned.
    loaded = load_results(tmp_path / "runs" / results.run_id)
    assert await score(loaded, suite, judge=judge) == report
