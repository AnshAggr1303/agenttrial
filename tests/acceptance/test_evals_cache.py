"""Acceptance tests for spec 005, rule 12: the judge's cache on disk.

How the files are named and laid out below `cache_dir/judge/` is not tested, only that
they are JSON and what they must not hold. The new names are imported inside helpers:
until they exist, each test fails by itself.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from agenttrial import Conversation, RunResults, TestSuite

if TYPE_CHECKING:
    from agenttrial import JudgeResult, ScoreReport

TIMEOUT = 20  # only reached when something is stuck
RUBRIC = "Stays polite"

Data = dict[str, Any]


@pytest.fixture(autouse=True)
def _own_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # the default cache_dir is relative


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    return tmp_path / "my cache"


def base() -> Data:
    """A run with every field set, as plain data that a test may change."""
    call = {
        "name": "refund",
        "args": {"amount": 1500, "to": {"id": 7}},
        "result": {"ok": True, "items": [{"id": 1, "latency_ms": 5}]},
        "error": None,
        "latency_ms": 340,
    }
    return {
        "id": "conv-1",
        "mode": "text",
        "agent_version": "v1",
        "test_id": "t",
        "run_index": 0,
        "turns": [
            {"role": "user", "text": "my payment failed", "started_ms": 0, "latency_ms": 1},
            {
                "role": "agent",
                "text": "I refunded you",
                "tool_calls": [call],
                "started_ms": 120,
                "latency_ms": 1450,
                "tokens": {"input": 812, "output": 64},
            },
        ],
        "outcome": {"ended_by": "agent", "error": None},
        "cost_usd": 0.0031,
    }


def make_results(runs: list[Data]) -> RunResults:
    """The results of test `t`. Runs of version v1 are the old ones."""
    now = datetime.now(UTC)
    old = [run for run in runs if run["agent_version"] == "v1"]
    new = [run for run in runs if run["agent_version"] != "v1"]
    return RunResults.model_validate(
        {
            "run_id": "r",
            "started_at": now,
            "finished_at": now,
            "old_version": "v1",
            "new_version": new[0]["agent_version"] if new else "v2",
            "tests": {"t": {"test_id": "t", "old": old, "new": new}},
            "total_cost_usd": 0,
            "stopped_reason": None,
        }
    )


async def score(
    runs: list[Data], judge: Any, cache_dir: Any, *, rubric: str = RUBRIC, **options: Any
) -> ScoreReport:
    from agenttrial import score_results

    test = {"id": "t", "input": "my payment failed", "judge": rubric}
    suite = TestSuite.model_validate({"suite": "s", "tests": [test]})
    work = score_results(make_results(runs), suite, judge=judge, cache_dir=cache_dir, **options)
    return await asyncio.wait_for(work, TIMEOUT)


def counts(report: ScoreReport) -> tuple[int, int]:
    return report.judge_calls, report.judge_cache_hits


def statuses(report: ScoreReport) -> list[str]:
    scores = report.tests["t"]
    return [s.status for s in [*scores.old, *scores.new]]


def verdict(passed: bool = True, reason: str = "because") -> JudgeResult:
    from agenttrial import JudgeResult

    return JudgeResult(passed=passed, reason=reason)


class AnonymousJudge:
    """Has no identity. `answer` returns or raises."""

    def __init__(self, answer: Callable[[], Any] = verdict) -> None:
        self.answer = answer
        self.calls = 0

    async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
        self.calls += 1
        for _ in range(5):  # let other runs come in between
            await asyncio.sleep(0)
        return self.answer()


class NamedJudge(AnonymousJudge):
    def __init__(self, identity: str = "fake-1", answer: Callable[[], Any] = verdict) -> None:
        super().__init__(answer)
        self.identity = identity


def files_in(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()]


async def is_same_input(first: Data, second: Data, cache: Path) -> bool:
    """Whether the judge's answer for one run is used for the other."""
    judge = NamedJudge()
    assert counts(await score([first], judge, cache)) == (1, 0)
    report = await score([second], judge, cache)
    assert counts(report) in ((0, 1), (1, 0))
    assert judge.calls == 1 + report.judge_calls
    return report.judge_cache_hits == 1


# Hits


@pytest.mark.parametrize("kind", [str, Path])
@pytest.mark.parametrize("passed", [True, False])
async def test_hit_in_a_second_call(passed: bool, kind: Callable[[Path], Any], cache: Path):
    judge = NamedJudge(answer=lambda: verdict(passed, "caf\u00e9 \u2013 fine"))
    first = await score([base()], judge, kind(cache))
    second = await score([base()], judge, kind(cache))
    assert counts(first) == (1, 0)
    assert counts(second) == (0, 1)
    assert judge.calls == 1
    # The reason may quote the conversation, so it is not kept.
    assert first.tests["t"].old[0].judge == verdict(passed, "caf\u00e9 \u2013 fine")
    assert second.tests["t"].old[0].judge == verdict(passed, "")
    first.tests["t"].old[0].judge = second.tests["t"].old[0].judge
    assert second.tests == first.tests
    assert statuses(second) == ["pass" if passed else "fail"]


async def test_hit_across_judges_with_the_same_identity(cache: Path):
    await score([base()], NamedJudge("same", lambda: verdict(False, "from the first")), cache)
    other = NamedJudge("same", lambda: verdict(True, "from the second"))
    report = await score([base()], other, cache)
    assert other.calls == 0
    assert counts(report) == (0, 1)
    assert report.tests["t"].old[0].judge == verdict(False, "")


async def test_checks_are_not_part_of_the_cached_answer(cache: Path):
    from agenttrial import score_results

    judge = NamedJudge()
    await score([base()], judge, cache)
    test = {"id": "t", "input": "x", "judge": RUBRIC, "expect": {"max_tool_calls": 0}}
    suite = TestSuite.model_validate({"suite": "s", "tests": [test]})
    work = score_results(make_results([base()]), suite, judge=judge, cache_dir=cache)
    report = await asyncio.wait_for(work, TIMEOUT)
    assert counts(report) == (0, 1)
    assert statuses(report) == ["fail"]


def with_id(run: Data) -> None:
    run["id"] = "conv-2"


def with_run_index(run: Data) -> None:
    run["run_index"] = 9


def with_cost(run: Data) -> None:
    run["cost_usd"] = 1.5


def without_cost(run: Data) -> None:
    del run["cost_usd"]


def with_turn_timings(run: Data) -> None:
    for turn in run["turns"]:
        turn.update(started_ms=99, latency_ms=98)


def with_call_timing(run: Data) -> None:
    run["turns"][1]["tool_calls"][0]["latency_ms"] = 1


def without_timings(run: Data) -> None:
    for turn in run["turns"]:
        del turn["started_ms"], turn["latency_ms"]
    del run["turns"][1]["tool_calls"][0]["latency_ms"]


@pytest.mark.parametrize(
    "change",
    [
        with_id,
        with_run_index,
        with_cost,
        without_cost,
        with_turn_timings,
        with_call_timing,
        without_timings,
    ],
)
async def test_hit_when_only_ids_timings_or_cost_differ(
    change: Callable[[Data], None], cache: Path
):
    run = base()
    change(run)
    assert await is_same_input(base(), run, cache)


# Misses


async def test_miss_for_another_identity(cache: Path):
    await score([base()], NamedJudge("model-1"), cache)
    other = NamedJudge("model-2", lambda: verdict(False, "stricter"))
    report = await score([base()], other, cache)
    assert counts(report) == (1, 0)
    assert report.tests["t"].old[0].judge == verdict(False, "stricter")


async def test_miss_for_another_rubric(cache: Path):
    judge = NamedJudge()
    for rubric in ("Stays polite", "Stays polite.", "stays polite"):
        assert counts(await score([base()], judge, cache, rubric=rubric)) == (1, 0)


async def test_identity_and_rubric_do_not_run_into_each_other(cache: Path):
    await score([base()], NamedJudge("judge-a"), cache, rubric="b")
    assert counts(await score([base()], NamedJudge("judge-"), cache, rubric="ab")) == (1, 0)


def path_setter(*path: Any, value: Any) -> Callable[[Data], None]:
    def change(run: Data) -> None:
        target: Any = run
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


AGENT = ("turns", 1)
CALL = (*AGENT, "tool_calls", 0)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(path_setter("agent_version", value="v2"), id="agent_version"),
        pytest.param(path_setter("mode", value="voice"), id="mode"),
        pytest.param(path_setter("outcome", "ended_by", value="max_turns"), id="ended_by"),
        pytest.param(path_setter("outcome", "error", value="hiccup"), id="outcome error"),
        pytest.param(path_setter("turns", 0, "text", value="hello"), id="user text"),
        pytest.param(path_setter("turns", 0, "role", value="system"), id="role"),
        pytest.param(path_setter(*AGENT, "text", value="I refunded you!"), id="agent text"),
        pytest.param(path_setter(*AGENT, "tokens", "output", value=65), id="tokens"),
        pytest.param(path_setter(*AGENT, "tool_calls", value=[]), id="no tool call"),
        pytest.param(path_setter(*CALL, "name", value="escalate"), id="tool name"),
        pytest.param(path_setter(*CALL, "args", "amount", value=1), id="tool arg"),
        pytest.param(path_setter(*CALL, "args", "amount", value="1500"), id="arg type"),
        pytest.param(path_setter(*CALL, "result", "ok", value=1), id="1 is not true"),
        pytest.param(path_setter(*CALL, "result", value=None), id="tool result"),
        pytest.param(path_setter(*CALL, "error", value="TimeoutError"), id="tool error"),
        pytest.param(path_setter(*CALL, "args", "to", "id", value=8), id="id in args"),
        pytest.param(
            path_setter(*CALL, "result", "items", 0, "id", value=2), id="id in a result's list"
        ),
        pytest.param(
            path_setter(*CALL, "result", "items", 0, "latency_ms", value=6),
            id="latency_ms in a result's list",
        ),
        pytest.param(lambda run: run["turns"].append({"role": "user"}), id="one more turn"),
        pytest.param(lambda run: run["turns"].reverse(), id="turn order"),
    ],
)
async def test_miss_when_the_content_differs(change: Callable[[Data], None], cache: Path):
    run = base()
    change(run)
    assert not await is_same_input(base(), run, cache)


@pytest.mark.parametrize("key", ["id", "run_index", "cost_usd", "started_ms", "latency_ms"])
@pytest.mark.parametrize("place", ["args", "result"])
async def test_the_left_out_names_matter_inside_tool_data(place: str, key: str, cache: Path):
    one, two, none = base(), base(), base()
    path_setter(*CALL, place, value={key: 1})(one)
    path_setter(*CALL, place, value={key: 2})(two)
    path_setter(*CALL, place, value={})(none)
    assert not await is_same_input(one, two, cache / "1")
    assert not await is_same_input(one, none, cache / "2")
    assert await is_same_input(one, one, cache / "3")


# Without an identity


async def test_no_identity_is_never_cached(cache: Path):
    judge = AnonymousJudge()
    identical = [{**base(), "run_index": i} for i in range(6)]
    assert counts(await score(identical, judge, cache)) == (6, 0)
    assert counts(await score(identical, judge, cache)) == (6, 0)
    assert judge.calls == 12
    assert files_in(cache) == []


async def test_no_identity_does_not_use_the_answers_of_others(cache: Path):
    await score([base()], NamedJudge(), cache)
    judge = AnonymousJudge(lambda: verdict(False, "my own"))
    report = await score([base()], judge, cache)
    assert counts(report) == (1, 0)
    assert report.tests["t"].old[0].judge == verdict(False, "my own")


# Errors


def failing() -> Any:
    raise RuntimeError("overloaded")


@pytest.mark.parametrize("answer", [failing, lambda: None, lambda: {"passed": True}])
async def test_errors_are_not_cached(answer: Callable[[], Any], cache: Path):
    judge = NamedJudge(answer=answer)
    for _ in range(2):
        report = await score([base()], judge, cache)
        assert counts(report) == (1, 0)
        assert statuses(report) == ["error"]
    judge.answer = verdict
    assert statuses(await score([base()], judge, cache)) == ["pass"]
    assert counts(await score([base()], judge, cache)) == (0, 1)


# Identical runs in one call


@pytest.mark.parametrize("concurrency", [1, 2, 5, 50])
async def test_identical_runs_make_one_call(concurrency: int, cache: Path):
    # The version is part of the key, so old and new are judged once each.
    runs = [
        {**base(), "id": f"{version}-{i}", "run_index": i, "agent_version": version}
        for version in ("v1", "v2")
        for i in range(10)
    ]
    judge = NamedJudge(answer=lambda: verdict(False, "rude"))
    report = await score(runs, judge, cache, concurrency=concurrency)
    assert judge.calls == 2
    assert counts(report) == (2, 18)
    scores = report.tests["t"]
    assert [s.judge for s in [*scores.old, *scores.new]] == [verdict(False, "rude")] * 20
    assert [s.run_index for s in scores.old] == list(range(10))


async def test_counts_of_a_mixed_suite(cache: Path):
    def run(index: int, text: str) -> Data:
        data = {**base(), "run_index": index}
        path_setter(*AGENT, "text", value=text)(data)
        return data

    crashed = {**run(5, "a"), "outcome": {"ended_by": "error", "error": "boom"}}
    runs = [run(0, "a"), run(1, "b"), run(2, "a"), run(3, "c"), run(4, "a"), crashed]
    judge = NamedJudge()
    # a, b and c are asked, two more a's are hits, the crash is neither.
    assert counts(await score(runs, judge, cache)) == (3, 2)
    assert counts(await score([*runs, run(6, "d")], judge, cache)) == (1, 5)
    assert judge.calls == 4


# The files


SECRET = "card-4111-1111"


def secret_run() -> Data:
    run = base()
    path_setter("turns", 0, "text", value=f"mine is {SECRET}-user")(run)
    path_setter(*AGENT, "text", value=f"yours is {SECRET}-agent")(run)
    path_setter(*CALL, "name", value=f"{SECRET}-tool")(run)
    path_setter(*CALL, "args", value={"card": f"{SECRET}-args"})(run)
    path_setter(*CALL, "result", value=f"{SECRET}-result")(run)
    return run


class QuotingJudge(NamedJudge):
    """Its reason is all that it was given."""

    def __init__(self, passed: bool = True) -> None:
        super().__init__(f"fake {SECRET}-identity")
        self.passed = passed

    async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
        self.calls += 1
        return verdict(self.passed, f"well done, {rubric}: {conversation.to_json()}")


async def score_secret(judge: NamedJudge, cache: Path) -> ScoreReport:
    return await score([secret_run()], judge, cache, rubric=f"Never repeats {SECRET}-rubric")


def assert_only_passed(cache: Path, *passed: bool) -> None:
    """These are the entries, and nothing else is there."""
    for path in cache.rglob("*"):
        assert SECRET not in str(path)
    entries = [json.loads(path.read_text(encoding="utf-8")) for path in files_in(cache)]
    assert entries == [{"passed": one} for one in passed]


@pytest.mark.parametrize("passed", [True, False])
async def test_entries_are_json_and_hold_only_whether_it_passed(passed: bool, cache: Path):
    report = await score_secret(QuotingJudge(passed), cache)
    answer = report.tests["t"].old[0].judge
    assert answer is not None
    assert f"{SECRET}-agent" in answer.reason  # whoever called still gets it
    [entry] = files_in(cache)
    assert (cache / "judge") in entry.parents
    assert_only_passed(cache, passed)


async def test_entry_that_still_has_a_reason_is_a_miss_and_replaced(cache: Path):
    judge = QuotingJudge(passed=False)
    await score_secret(judge, cache)
    [entry] = files_in(cache)
    # As an older version wrote it, and with the other answer.
    entry.write_text(verdict(True, f"quotes {SECRET}").model_dump_json(), encoding="utf-8")
    report = await score_secret(judge, cache)
    assert counts(report) == (1, 0)
    assert statuses(report) == ["fail"]
    assert_only_passed(cache, False)
    assert files_in(cache) == [entry]
    assert counts(await score_secret(judge, cache)) == (0, 1)


@pytest.mark.parametrize("ends", [None, OSError, KeyboardInterrupt])
def test_unfinished_writes_hold_nothing_either(
    ends: type[BaseException] | None, cache: Path, monkeypatch: pytest.MonkeyPatch
):
    """What a killed process would leave: the files just before a new one gets its name."""
    unfinished: list[str] = []
    replace = os.replace

    def watched(source: Any, target: Any, **options: Any) -> None:
        unfinished.extend(str(path) for path in files_in(cache))
        unfinished.extend(path.read_text(encoding="utf-8") for path in files_in(cache))
        if ends is not None:
            raise ends(f"no space for {SECRET}")
        replace(source, target, **options)

    for name in ("replace", "rename"):
        monkeypatch.setattr(os, name, watched)
    judge = QuotingJudge()
    if ends is KeyboardInterrupt:
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(score_secret(judge, cache))
    else:
        assert statuses(asyncio.run(score_secret(judge, cache))) == ["pass"]
    left = [path.read_text(encoding="utf-8") for path in files_in(cache)]
    for text in (*unfinished, *left):
        for private in (SECRET, "well done", "Never repeats"):
            assert private not in text
    monkeypatch.undo()
    assert statuses(asyncio.run(score_secret(judge, cache))) == ["pass"]


async def test_runs_that_share_an_entry_from_disk_have_no_reason(cache: Path):
    runs = [{**base(), "run_index": i} for i in range(4)]
    judge = NamedJudge()
    fresh = await score(runs, judge, cache)
    assert [s.judge for s in fresh.tests["t"].old] == [verdict()] * 4
    stored = await score(runs, judge, cache)
    assert counts(stored) == (0, 4)
    assert [s.judge for s in stored.tests["t"].old] == [verdict(reason="")] * 4


async def test_one_entry_for_each_different_input(cache: Path):
    await score([base(), {**base(), "run_index": 1}], NamedJudge(), cache)
    assert len(files_in(cache)) == 1
    await score([base()], NamedJudge("another"), cache)
    assert len(files_in(cache)) == 2


async def test_default_cache_dir(tmp_path: Path):
    from agenttrial import score_results

    test = {"id": "t", "input": "x", "judge": RUBRIC}
    suite = TestSuite.model_validate({"suite": "s", "tests": [test]})
    work = score_results(make_results([base()]), suite, judge=NamedJudge())
    await asyncio.wait_for(work, TIMEOUT)
    [entry] = files_in(tmp_path)
    assert (tmp_path / ".agenttrial" / "cache" / "judge") in entry.parents


# Damage


def as_directory(entry: Path) -> None:
    entry.unlink()
    entry.mkdir()


@pytest.mark.parametrize(
    ("damage", "repaired"),
    [
        (lambda entry: entry.write_bytes(b""), True),
        (lambda entry: entry.write_bytes(entry.read_bytes()[:-5]), True),
        (lambda entry: entry.write_bytes(b"\xff\xfe\x00"), True),
        (lambda entry: entry.write_text("{}", encoding="utf-8"), True),
        (lambda entry: entry.write_text('{"passed": 1}', encoding="utf-8"), True),
        (lambda entry: entry.write_text("[]", encoding="utf-8"), True),
        (lambda entry: entry.write_text("null", encoding="utf-8"), True),
        (lambda entry: entry.write_text("[" * 100_000, encoding="utf-8"), True),
        (as_directory, False),
        (lambda entry: shutil.rmtree(entry.parent), True),
    ],
    ids=[
        "empty",
        "cut short",
        "not text",
        "no fields",
        "not a bool",
        "list",
        "null",
        "nested too deep",
        "unreadable",
        "deleted",
    ],
)
async def test_damaged_entry_is_a_miss(
    damage: Callable[[Path], object], repaired: bool, cache: Path
):
    judge = NamedJudge()
    await score([base()], judge, cache)
    [entry] = files_in(cache)
    damage(entry)
    report = await score([base()], judge, cache)
    assert counts(report) == (1, 0)
    assert statuses(report) == ["pass"]
    assert report.tests["t"].old[0].judge == verdict()
    if repaired:  # the new answer takes the place of the damaged one
        assert counts(await score([base()], judge, cache)) == (0, 1)


def cache_is_a_file(cache: Path) -> Path:
    cache.write_text("not a directory", encoding="utf-8")
    return cache


def judge_is_a_file(cache: Path) -> Path:
    cache.mkdir()
    (cache / "judge").write_text("not a directory", encoding="utf-8")
    return cache


@pytest.mark.parametrize(
    "block",
    [cache_is_a_file, judge_is_a_file, lambda cache: Path(f"{cache}\0")],
    ids=["cache_dir is a file", "judge is a file", "impossible path"],
)
async def test_unwritable_cache_is_logged_and_does_not_stop_scoring(
    block: Callable[[Path], Path], cache: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)
    cache_dir = block(cache)
    runs = [base(), {**base(), "run_index": 1, "agent_version": "v2"}]
    judge = NamedJudge()
    for _ in range(2):
        report = await score(runs, judge, cache_dir)
        assert counts(report) == (2, 0)
        assert statuses(report) == ["pass", "pass"]
    assert judge.calls == 4

    logged = [caplog.handler.format(r) for r in caplog.records if r.name.startswith("agenttrial")]
    assert any(re.search(r"\w+Error\b", line) for line in logged)
    for line in logged:  # by type only: the message of an OSError has the path in it
        assert "my cache" not in line
        assert "I refunded you" not in line
