"""Acceptance tests for the `simulated` flag of `record_usage` (issue #8, extra 1).

`Conversation.cost_simulated` says that a run's cost is made up. It is bookkeeping: it must
not change what a judge sees, or whether it is asked.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import agenttrial
from agenttrial import Conversation, JudgeResult, RunResults, TestRuns, TestSuite
from agenttrial.runner import load_results

ADR = Path(__file__).parents[2] / "docs" / "adr" / "0001-common-format.md"
SUITE = TestSuite.model_validate(
    {"suite": "s", "tests": [{"id": "t", "input": "Hi", "judge": "Is polite", "runs": 1}]}
)


async def run_with(*reports: dict[str, Any]) -> Conversation:
    @agenttrial.agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        for report in reports:
            agenttrial.record_usage(**report)
        return "Hello"

    conv = await bot.run([{"role": "user", "text": "Hi"}])
    assert conv.outcome.error is None, conv.outcome.error
    return conv


@pytest.mark.parametrize(
    ("reports", "expected"),
    [
        ([], False),
        ([{"cost_usd": 0.5}], False),
        ([{"cost_usd": 0.5, "simulated": False}], False),
        ([{"cost_usd": 0.5, "simulated": True}], True),
        ([{"cost_usd": 0, "simulated": True}], True),
        ([{"cost_usd": 0.5, "simulated": True}, {"cost_usd": 0.5}], True),
        ([{"cost_usd": 0.5}, {"cost_usd": 0.5, "simulated": True}], True),
        ([{"input_tokens": 5, "output_tokens": 5, "simulated": True}], False),
        ([{"input_tokens": 5, "simulated": True}, {"cost_usd": 0.5}], False),
        ([{"simulated": True}], False),
        ([{"cost_usd": -1, "simulated": True}, {"cost_usd": 0.5}], False),  # dropped
    ],
)
async def test_true_if_any_cost_was_simulated(reports: list[dict[str, Any]], expected: bool):
    conv = await run_with(*reports)
    assert conv.cost_simulated is expected
    costs = [r["cost_usd"] for r in reports if r.get("cost_usd", -1) >= 0]
    assert conv.cost_usd == (sum(costs) if costs else None)


@pytest.mark.parametrize("value", [1, 0, "yes", "", None, [True]])
async def test_not_a_bool_drops_the_whole_report(value: Any):
    bad = {"input_tokens": 100, "output_tokens": 100, "cost_usd": 9.0, "simulated": value}
    conv = await run_with(bad, {"input_tokens": 1, "output_tokens": 2, "cost_usd": 0.5})
    assert conv.cost_simulated is False
    assert conv.cost_usd == 0.5
    assert conv.total_tokens == 3


def test_does_nothing_outside_a_run():
    agenttrial.record_usage(cost_usd=1.0, simulated=True)


async def test_format_stays_compatible():
    conv = await run_with({"cost_usd": 0.5, "simulated": True})
    assert conv.schema_version == agenttrial.SCHEMA_VERSION == 1
    assert Conversation.from_json(conv.to_json()) == conv
    # As written before the field existed.
    data = json.loads(conv.to_json())
    assert data.pop("cost_simulated") is True
    assert Conversation.from_json(json.dumps(data)).cost_simulated is False
    assert "cost_simulated" in ADR.read_text(encoding="utf-8")


async def test_flag_survives_saving(tmp_path: Path):
    def bot(version: str, simulated: bool) -> Any:
        @agenttrial.agent(version=version)
        def reply(messages: list[dict[str, Any]]) -> str:
            agenttrial.record_usage(cost_usd=0.5, simulated=simulated)
            return "Hello"

        return reply

    results = await agenttrial.run_suite(
        SUITE, old=bot("a", True), new=bot("b", False), runs_dir=tmp_path
    )
    loaded = load_results(tmp_path / results.run_id)
    assert loaded == results
    [old], [new] = loaded.tests["t"].old, loaded.tests["t"].new
    assert (old.cost_simulated, new.cost_simulated) == (True, False)


# The judge


def results_with(simulated: bool) -> RunResults:
    now = datetime.now(UTC)
    conv = Conversation.model_validate(
        {
            "id": "1",
            "agent_version": "a",
            "test_id": "t",
            "run_index": 0,
            "turns": [{"role": "user", "text": "Hi"}, {"role": "agent", "text": "Hello"}],
            "outcome": {"ended_by": "agent"},
            "cost_usd": 0.5,
            "cost_simulated": simulated,
        }
    )
    return RunResults(
        run_id="r",
        started_at=now,
        finished_at=now,
        old_version="a",
        new_version="b",
        tests={"t": TestRuns(test_id="t", old=[conv], new=[])},
        total_cost_usd=0.5,
        stopped_reason=None,
    )


async def test_flag_does_not_ask_the_judge_again(tmp_path: Path):
    class FakeJudge:
        identity = "fake-1"

        async def grade(self, rubric: str, conversation: Conversation) -> JudgeResult:
            return JudgeResult(passed=True, reason="fine")

    counts = []
    for simulated in (False, True):
        report = await agenttrial.score_results(
            results_with(simulated), SUITE, judge=FakeJudge(), cache_dir=tmp_path
        )
        counts.append((report.judge_calls, report.judge_cache_hits))
    assert counts == [(1, 0), (0, 1)]


async def test_flag_is_not_shown_to_the_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    requests: list[str] = []

    class Client:
        def __init__(self, **_: Any) -> None:
            self.messages = self

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *_: object) -> None:
            pass

        async def create(self, **request: Any) -> Any:
            requests.append(json.dumps(request))
            part = SimpleNamespace(type="text", text='{"passed": true, "reason": "fine"}')
            return SimpleNamespace(stop_reason="end_turn", content=[part])

    module = ModuleType("anthropic")
    module.__dict__["AsyncAnthropic"] = Client
    monkeypatch.setitem(sys.modules, "anthropic", module)
    judge = agenttrial.AnthropicJudge(api_key="sk-ant-test-FAKE")
    for simulated in (False, True):
        await agenttrial.score_results(
            results_with(simulated),
            SUITE,
            judge=judge,
            cache_dir=tmp_path / str(simulated),  # a cache each, so that both are asked
        )
    assert len(requests) == 2
    assert requests[0] == requests[1]
    assert "Hello" in requests[0]
    assert "simulated" not in requests[0]
