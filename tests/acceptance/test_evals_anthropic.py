"""Acceptance tests for spec 005, rule 13: `AnthropicJudge`, without network or package.

A fake `anthropic` module takes the place of the real one. It has only what the spec
says is used: `AsyncAnthropic(...).messages.create(...)`. The prompt's wording and any
optional request parameters are left open. That agenttrial can be imported without the
package is tested in test_evals_score.py.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from datetime import UTC, datetime
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from agenttrial import Conversation, RunResults, TestSuite

if TYPE_CHECKING:
    from agenttrial import AnthropicJudge, ScoreReport

TIMEOUT = 20  # only reached when something is stuck
KEY = "sk-ant-test-FAKE-1234567890"
RUBRIC = "Confirms the zebra amount"
GOOD = '{"passed": true, "reason": "well done"}'
VERSION = "v2-ostrich-prompt"

USER_TEXT = "my walrus payment failed"
AGENT_TEXT = "I refunded your walrus"


def reply(text: str | None, stop_reason: str = "end_turn") -> SimpleNamespace:
    """Shaped like the SDK's Message. `None` gives a message without any content."""
    content = [] if text is None else [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(
        id="msg_1",
        type="message",
        role="assistant",
        model="fake",
        content=content,
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class FakeSDK:
    """What the fake module was asked, and what it answers."""

    def __init__(self) -> None:
        self.answer: Any = reply(GOOD)  # an exception is raised
        self.requests: list[dict[str, Any]] = []
        self.keys: list[str | None] = []  # the key of the client, for each request

    def module(self) -> ModuleType:
        sdk = self

        class Messages:
            def __init__(self, key: str | None) -> None:
                self._key = key

            async def create(self, **request: Any) -> Any:
                sdk.requests.append(request)
                sdk.keys.append(self._key)
                await asyncio.sleep(0)
                if isinstance(sdk.answer, Exception):
                    raise sdk.answer
                return sdk.answer

        class AsyncAnthropic:
            def __init__(self, *, api_key: str | None = None, **_: Any) -> None:
                # The real client reads the variable by itself too.
                self.messages = Messages(api_key or os.environ.get("ANTHROPIC_API_KEY"))

            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *_: object) -> None:
                pass

            async def close(self) -> None:
                pass

        module = ModuleType("anthropic")
        module.__spec__ = ModuleSpec("anthropic", None)
        module.__dict__["AsyncAnthropic"] = AsyncAnthropic
        return module


@pytest.fixture(autouse=True)
def sdk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSDK:
    """Installs the fake, with no key in the environment."""
    fake = FakeSDK()
    monkeypatch.setitem(sys.modules, "anthropic", fake.module())
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    return fake


def make_judge(*args: Any, **options: Any) -> AnthropicJudge:
    from agenttrial import AnthropicJudge

    return AnthropicJudge(*args, **options)


async def score(judge: AnthropicJudge) -> ScoreReport:
    """Score one run, of the new version, with this judge."""
    from agenttrial import score_results

    test = {"id": "t", "input": USER_TEXT, "judge": RUBRIC}
    suite = TestSuite.model_validate({"suite": "s", "tests": [test]})
    call = {
        "name": "refund_tool",
        "args": {"txn": "arg-pelican"},
        "result": {"note": "result-lemur"},
    }
    run = Conversation.model_validate(
        {
            "id": "c",
            "agent_version": VERSION,
            "test_id": "t",
            "run_index": 0,
            "turns": [
                {"role": "user", "text": USER_TEXT},
                {"role": "agent", "text": AGENT_TEXT, "tool_calls": [call]},
            ],
            "outcome": {"ended_by": "agent"},
        }
    )
    now = datetime.now(UTC)
    results = RunResults.model_validate(
        {
            "run_id": "r",
            "started_at": now,
            "finished_at": now,
            "old_version": "v1",
            "new_version": VERSION,
            "tests": {"t": {"test_id": "t", "old": [], "new": [run]}},
            "total_cost_usd": 0,
            "stopped_reason": None,
        }
    )
    work = score_results(results, suite, judge=judge, cache_dir="cache")
    return await asyncio.wait_for(work, TIMEOUT)


def as_text(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


# Creating one


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_missing_key(value: str | None, monkeypatch: pytest.MonkeyPatch):
    if value is not None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        make_judge()


def test_missing_package(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes the import fail
    with pytest.raises(ImportError, match="pip install anthropic") as caught:
        make_judge(api_key=KEY)
    # On PyPI, agenttrial is someone else's package.
    assert "agenttrial[anthropic]" not in str(caught.value)


async def test_key_from_the_argument(sdk: FakeSDK):
    await score(make_judge(api_key=KEY))
    assert sdk.keys == [KEY]


async def test_key_from_the_environment(sdk: FakeSDK, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    await score(make_judge())
    assert sdk.keys == [KEY]


async def test_the_argument_wins_over_the_environment(
    sdk: FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-another")
    await score(make_judge(api_key=KEY))
    assert sdk.keys == [KEY]


# The request


async def test_default_model(sdk: FakeSDK):
    await score(make_judge(api_key=KEY))
    assert [request["model"] for request in sdk.requests] == ["claude-haiku-5-5"]


async def test_any_model(sdk: FakeSDK):
    await score(make_judge("some/other-model:1", api_key=KEY))
    await score(make_judge(model="claude-next", api_key=KEY))
    assert [request["model"] for request in sdk.requests] == ["some/other-model:1", "claude-next"]


async def test_the_model_sees_the_rubric_and_the_conversation_but_not_the_version(sdk: FakeSDK):
    await score(make_judge(api_key=KEY))
    [request] = sdk.requests
    sent = as_text(request)
    for expected in (
        RUBRIC,
        USER_TEXT,
        AGENT_TEXT,
        "refund_tool",
        "arg-pelican",
        "result-lemur",
    ):
        assert expected in sent
    assert VERSION not in sent
    assert KEY not in sent


async def test_the_conversation_is_sent_as_data(sdk: FakeSDK):
    # Not among the instructions, and not as something the judge itself said.
    await score(make_judge(api_key=KEY))
    [request] = sdk.requests
    own = [message for message in request["messages"] if message["role"] != "user"]
    for text in (USER_TEXT, AGENT_TEXT, "result-lemur"):
        assert text not in as_text(request.get("system"))
        assert text not in as_text(own)


# The reply


@pytest.mark.parametrize(
    ("text", "passed", "reason"),
    [
        (GOOD, True, "well done"),
        ('{"passed": false, "reason": "rude"}', False, "rude"),
        ('\n {\n "reason": "",\n "passed": false}\n', False, ""),
        ('{"passed": true, "reason": "says \\"caf\\u00e9\\" {ok}"}', True, 'says "caf\u00e9" {ok}'),
    ],
    ids=["passed", "failed", "spaces and no reason", "escapes"],
)
async def test_good_reply(text: str, passed: bool, reason: str, sdk: FakeSDK):
    sdk.answer = reply(text)
    report = await score(make_judge(api_key=KEY))
    [result] = report.tests["t"].new
    assert result.status == ("pass" if passed else "fail")
    assert result.judge is not None
    assert (result.judge.passed, result.judge.reason) == (passed, reason)
    assert (report.judge_calls, report.judge_cache_hits) == (1, 0)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(reply(None), id="no content"),
        pytest.param(reply(""), id="empty"),
        pytest.param(reply("It passed."), id="prose"),
        pytest.param(reply('{"passed": true, "reason": "well'), id="malformed"),
        pytest.param(reply("[]"), id="list"),
        pytest.param(reply("null"), id="null"),
        pytest.param(reply("true"), id="bare true"),
        pytest.param(reply("{}"), id="no fields"),
        pytest.param(reply('{"passed": true}'), id="no reason"),
        pytest.param(reply('{"reason": "fine"}'), id="no passed"),
        pytest.param(reply('{"passed": "yes", "reason": "fine"}'), id="passed is yes"),
        pytest.param(reply('{"passed": "true", "reason": "fine"}'), id="passed is a string"),
        pytest.param(reply('{"passed": 1, "reason": "fine"}'), id="passed is 1"),
        pytest.param(reply('{"passed": null, "reason": "fine"}'), id="passed is null"),
        pytest.param(reply('{"passed": true, "reason": 5}'), id="reason is 5"),
        pytest.param(reply('{"passed": true, "reason": null}'), id="reason is null"),
        pytest.param(reply('{"passed": true, "reason": "a", "score": 3}'), id="another key"),
        pytest.param(reply(None, "refusal"), id="refused"),
        pytest.param(reply(GOOD, "refusal"), id="refused after a good text"),
        pytest.param(reply('{"passed": true, "rea', "max_tokens"), id="cut off"),
        pytest.param(reply(GOOD, "max_tokens"), id="cut off after a good text"),
        pytest.param(ConnectionError("no route"), id="request fails"),
    ],
)
async def test_bad_reply_is_an_error_and_not_cached(answer: Any, sdk: FakeSDK):
    judge = make_judge(api_key=KEY)
    sdk.answer = answer
    report = await score(judge)
    [result] = report.tests["t"].new
    assert result.status == "error"
    assert result.error is not None
    assert result.error.startswith("judge: ")
    assert result.judge is None
    assert report.judge_calls == 1

    sdk.answer = reply(GOOD)
    report = await score(judge)
    assert report.tests["t"].new[0].status == "pass"
    assert (report.judge_calls, report.judge_cache_hits) == (1, 0)


# Identity


def test_identity_depends_on_the_model():
    identity = make_judge("model-1", api_key=KEY).identity
    assert isinstance(identity, str)
    assert identity
    assert make_judge("model-1", api_key=KEY).identity == identity
    assert make_judge("model-2", api_key=KEY).identity != identity


async def test_answers_are_cached_for_each_model(sdk: FakeSDK):
    first = await score(make_judge("model-1", api_key=KEY))
    again = await score(make_judge("model-1", api_key=KEY))
    other = await score(make_judge("model-2", api_key=KEY))
    assert [r.judge_calls for r in (first, again, other)] == [1, 0, 1]
    assert [r.judge_cache_hits for r in (first, again, other)] == [0, 1, 0]
    assert len(sdk.requests) == 2


# Secrets


@pytest.mark.parametrize("from_env", [False, True], ids=["argument", "environment"])
def test_the_key_is_not_shown(from_env: bool, monkeypatch: pytest.MonkeyPatch):
    if from_env:
        monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    judge = make_judge() if from_env else make_judge(api_key=KEY)
    for shown in (repr(judge), str(judge), judge.identity):
        assert KEY not in shown


@pytest.mark.parametrize(
    "answer",
    [
        reply(GOOD),
        reply(f"{USER_TEXT} {AGENT_TEXT}"),
        reply(f"{USER_TEXT} {AGENT_TEXT}", "max_tokens"),
        RuntimeError(f"bad request: {USER_TEXT} {AGENT_TEXT}"),
    ],
    ids=["good", "malformed", "cut off", "request fails"],
)
async def test_nothing_secret_is_logged(
    answer: Any, sdk: FakeSDK, caplog: pytest.LogCaptureFixture, tmp_path: Path
):
    caplog.set_level(logging.DEBUG)
    sdk.answer = answer
    await score(make_judge(api_key=KEY))
    assert len(sdk.requests) == 1
    for record in caplog.records:
        line = caplog.handler.format(record)  # with its traceback
        assert KEY not in line
        if record.levelno > logging.DEBUG:
            assert USER_TEXT not in line
            assert AGENT_TEXT not in line
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert KEY not in path.read_text(encoding="utf-8")
