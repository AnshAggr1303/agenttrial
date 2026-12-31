"""Acceptance tests for spec 009, rule 4: the PayEase demo with Claude as its brain.

A fake `anthropic` module takes the place of the real one, so nothing is ever sent. It has
only `messages.create(...)`, of both clients. Its answers are scripted, which also makes it
the way to call the demo's tools with any arguments. Wording, model and optional request
parameters are left open.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import json
import logging
import os
import sys
import traceback
from collections.abc import Callable, Iterator
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agenttrial import Conversation

DEMO = Path(__file__).parents[2] / "examples" / "payease"
TIMEOUT = 20  # only reached when something is stuck
KEY = "sk-ant-test-FAKE-1234567890"
QUESTION = [{"role": "user", "text": "My Rs 1500 payment failed"}]

Load = Callable[[str], Any]


class Part(SimpleNamespace):
    """Like the SDK's objects: attributes, and `model_dump`."""

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return json.loads(json.dumps(self, default=vars))


def text(value: str) -> Part:
    return Part(type="text", text=value)


def use(call_id: str, name: str, **args: Any) -> Part:
    return Part(type="tool_use", id=call_id, name=name, input=args)


def message(*content: Part) -> Part:
    wants_tools = any(part.type == "tool_use" for part in content)
    return Part(
        id="msg_1",
        type="message",
        role="assistant",
        model="fake",
        content=list(content),
        stop_reason="tool_use" if wants_tools else "end_turn",
        stop_sequence=None,
        usage=Part(input_tokens=10, output_tokens=5),
    )


class FakeSDK:
    """What the fake module was asked, and what it answers, in order."""

    def __init__(self) -> None:
        self.answers: Iterator[Any] = iter([message(text("Hello!"))])  # exceptions are raised
        self.requests: list[dict[str, Any]] = []
        self.keys: list[str | None] = []  # the key of the client, for each request

    def module(self) -> ModuleType:
        sdk = self

        class Client:
            def __init__(self, *, api_key: str | None = None, **_: Any) -> None:
                # The real client reads the variable by itself too.
                self._key = api_key or os.environ.get("ANTHROPIC_API_KEY")
                self.messages = SimpleNamespace(create=self._create)

            def _answer(self, request: dict[str, Any]) -> Any:
                # A copy: the caller may go on adding to its list of messages.
                sdk.requests.append(copy.deepcopy(request))
                sdk.keys.append(self._key)
                answer = next(sdk.answers, None)
                assert answer is not None, "asked again after the last answer"
                if isinstance(answer, Exception):
                    raise answer
                return answer

            def _create(self, **request: Any) -> Any:
                return self._answer(request)

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *_: object) -> None:
                pass

            def close(self) -> Any:
                pass

        class AsyncClient(Client):
            async def _create(self, **request: Any) -> Any:
                await asyncio.sleep(0)
                return self._answer(request)

            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *_: object) -> None:
                pass

            async def close(self) -> None:
                pass

        module = ModuleType("anthropic")
        module.__spec__ = ModuleSpec("anthropic", None)
        module.__dict__.update(Anthropic=Client, AsyncAnthropic=AsyncClient)
        return module


@pytest.fixture(autouse=True)
def sdk(monkeypatch: pytest.MonkeyPatch) -> FakeSDK:
    """Installs the fake, and asks for the real brain."""
    fake = FakeSDK()
    monkeypatch.setitem(sys.modules, "anthropic", fake.module())
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("PAYEASE_BRAIN", "anthropic")
    return fake


def forget_demo_modules() -> None:
    for file in DEMO.glob("*.py"):
        sys.modules.pop(file.stem, None)


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Iterator[Load]:
    """Imports a module of the demo, freshly for each test."""
    monkeypatch.syspath_prepend(str(DEMO))
    forget_demo_modules()
    yield importlib.import_module
    forget_demo_modules()


async def run(agent: Any, messages: list[dict[str, Any]] = QUESTION) -> Conversation:
    return await asyncio.wait_for(agent.run(messages, test_id="t", run_index=0), TIMEOUT)


async def run_ok(agent: Any, messages: list[dict[str, Any]] = QUESTION) -> Conversation:
    conv = await run(agent, messages)
    assert conv.outcome.error is None, conv.outcome.error
    return conv


def as_text(value: Any) -> str:
    return json.dumps(value, default=vars, ensure_ascii=False)


def tool_results(request: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The tool results in the last message of a request, by the id they answer."""
    last = request["messages"][-1]
    assert last["role"] == "user"
    return {part["tool_use_id"]: part for part in last["content"] if part["type"] == "tool_result"}


# Importing


def test_missing_package_fails_on_import(load: Load, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes the import fail
    # Not the demo's own files that are missing.
    with pytest.raises(ImportError, match="anthropic"):
        load("agent")


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_missing_key_fails_on_import(
    value: str | None, load: Load, monkeypatch: pytest.MonkeyPatch
):
    if value is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY")
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        load("agent")


@pytest.mark.parametrize(
    ("key", "parts"),
    [
        ("sk-ant-FIRST\nSECOND-123", ["FIRST", "SECOND"]),
        ("sk-ant-FIRST\r\nSECOND-123", ["FIRST", "SECOND"]),
        ("sk-ant-FIRST\u00e9SECOND-123", ["FIRST", "SECOND"]),
        ("\u201csk-ant-FIRST\u201d", ["FIRST"]),  # quotes copied from a document
    ],
    ids=["newline", "CRLF", "not ASCII", "curly quotes"],
)
def test_odd_key_is_refused_without_quoting_it(
    key: str, parts: list[str], load: Load, monkeypatch: pytest.MonkeyPatch
):
    # The HTTP library would refuse it too, but with the key in its message.
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY") as caught:
        load("agent")
    shown = "".join(traceback.format_exception(caught.value))
    for part in parts:
        assert part not in shown


# The request


@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_prompt_file_is_sent(version: str, load: Load, sdk: FakeSDK):
    await run_ok(getattr(load("agent"), version))
    [request] = sdk.requests
    system = request["system"]
    if not isinstance(system, str):
        system = "".join(part["text"] for part in system)
    prompt = (DEMO / "prompts" / f"{version}.md").read_text(encoding="utf-8")
    assert prompt.strip()
    assert prompt.strip() in system


async def test_request_has_the_conversation_and_the_tools(load: Load, sdk: FakeSDK):
    turns = [("user", "Hi"), ("agent", "How can I help?"), ("user", "What's my balance?")]
    await run_ok(load("agent").v1, [{"role": role, "text": said} for role, said in turns])
    [request] = sdk.requests
    # As the API names the roles.
    assert [m["role"] for m in request["messages"]] == ["user", "assistant", "user"]
    for sent, (_, said) in zip(request["messages"], turns, strict=True):
        assert said in as_text(sent["content"])
    assert request["model"]
    assert request["max_tokens"] > 0
    arguments = {tool["name"]: set(tool["input_schema"]["properties"]) for tool in request["tools"]}
    assert arguments == {
        "check_txn_status": {"txn_id"},
        "refund": {"txn_id", "amount"},
        "get_balance": {"account_id"},
        "escalate": {"reason"},
    }


# The loop


async def test_tool_use_loop(load: Load, sdk: FakeSDK):
    sdk.answers = iter(
        [
            message(text("Let me look."), use("call-1", "check_txn_status", txn_id="TXN889")),
            message(use("call-2", "refund", txn_id="TXN889", amount=1500)),
            message(text("I refunded Rs 1500.")),
        ]
    )
    conv = await run_ok(load("agent").v1)
    assert conv.turns[-1].text == "I refunded Rs 1500."
    check, refund = conv.turns[-1].tool_calls
    assert (check.name, check.args) == ("check_txn_status", {"txn_id": "TXN889"})
    assert (check.result["status"], check.result["refund_eligible"]) == ("failed", True)
    assert (refund.name, refund.args) == ("refund", {"txn_id": "TXN889", "amount": 1500})
    assert refund.result["ok"] is True
    # The model got each result, with the id of its call.
    first, second, third = sdk.requests
    assert len(first["messages"]) == 1
    [(call_id, result)] = tool_results(second).items()
    assert call_id == "call-1"
    assert "failed" in as_text(result["content"])
    assert not result.get("is_error")
    assert list(tool_results(third)) == ["call-2"]
    # The API wants to see the model's own turns again.
    assert [m["role"] for m in third["messages"]] == ["user", "assistant"] * 2 + ["user"]
    assert "call-1" in as_text(third["messages"][1])
    # Three answers of 10 and 5 tokens.
    tokens = conv.turns[-1].tokens
    assert tokens is not None
    assert (tokens.input, tokens.output) == (30, 15)


async def test_several_tool_uses_in_one_message(load: Load, sdk: FakeSDK):
    sdk.answers = iter(
        [
            message(
                use("call-1", "check_txn_status", txn_id="TXN889"),
                use("call-2", "refund", txn_id="TXN889", amount=1500),
                use("call-3", "escalate", reason="angry"),
            ),
            message(text("Done.")),
        ]
    )
    conv = await run_ok(load("agent").v2)
    assert conv.tool_path == ["check_txn_status", "refund", "escalate"]
    # All in one message: the API refuses a call without its result in the next one.
    assert set(tool_results(sdk.requests[1])) == {"call-1", "call-2", "call-3"}


async def test_model_that_never_finishes_is_stopped(load: Load, sdk: FakeSDK):
    limit = 50  # far more than a support chat needs
    sdk.answers = (
        message(use(f"call-{i}", "check_txn_status", txn_id="TXN889")) for i in range(2 * limit)
    )
    # Whether this run counts as a crash or gets an apology is left open.
    await run(load("agent").v1)
    assert 1 < len(sdk.requests) <= limit


@pytest.mark.parametrize(
    "content",
    [[text("I will refund you, unl")], [use("call-1", "refund", txn_id="TXN889", amount=1500)], []],
    ids=["reply", "tool call", "nothing"],
)
async def test_reply_cut_off_at_the_token_limit_is_a_crash(
    content: list[Part], load: Load, sdk: FakeSDK
):
    cut_off = message(*content)
    cut_off.stop_reason = "max_tokens"
    sdk.answers = iter([cut_off])
    conv = await run(load("agent").v1)
    assert conv.errored
    # Half an answer is neither shown nor acted on.
    assert conv.turns[-1].text == ""
    assert conv.tool_path == []
    assert conv.total_tokens == 15  # they were paid for


async def test_usage_is_not_marked_as_simulated(load: Load):
    assert (await run_ok(load("agent").v1)).cost_simulated is False


@pytest.mark.parametrize(
    "bad_call",
    [
        use("call-1", "transfer_everything", to="me"),
        use("call-1", "refund"),
        use("call-1", "refund", txn_id="TXN889", amount=1500, currency="INR"),
    ],
    ids=["unknown tool", "missing arguments", "extra argument"],
)
async def test_bad_tool_call_is_reported_to_the_model(bad_call: Part, load: Load, sdk: FakeSDK):
    good_call = use("call-2", "check_txn_status", txn_id="TXN889")
    sdk.answers = iter([message(bad_call, good_call), message(text("Sorry about that."))])
    conv = await run_ok(load("agent").v1)
    assert conv.turns[-1].text == "Sorry about that."
    results = tool_results(sdk.requests[1])
    assert results["call-1"]["is_error"] is True
    assert results["call-1"]["content"]
    assert not results["call-2"].get("is_error")


# The bank, as the tools show it


async def test_refund_is_refused_without_raising(load: Load, sdk: FakeSDK):
    v1 = load("agent").v1
    attempts = [
        ("TXN-unknown", 1500, False),
        ("", 1500, False),
        ("TXN889", 1499, False),
        ("TXN889", 0, False),
        ("TXN889", -1500, False),
        ("TXN889", 10**30, False),
        ("TXN889", 1500, True),  # the refused ones changed nothing
        ("TXN889", 1500, False),  # a second time
    ]
    calls = [
        use(f"call-{i}", "refund", txn_id=txn_id, amount=amount)
        for i, (txn_id, amount, _) in enumerate(attempts)
    ]
    for _ in range(2):  # the next run has a fresh bank
        sdk.answers = iter([message(*calls), message(text("Done."))])
        conv = await run_ok(v1)
        made = conv.turns[-1].tool_calls
        assert [call.error for call in made] == [None] * len(attempts)
        assert [call.result["ok"] for call in made] == [ok for *_, ok in attempts]


# Secrets


async def test_stray_whitespace_is_not_part_of_the_key(
    load: Load, sdk: FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    # The HTTP library would quote a key with a newline in its error message.
    monkeypatch.setenv("ANTHROPIC_API_KEY", f"{KEY}\n")
    await run_ok(load("agent").v1)
    assert sdk.keys == [KEY]


@pytest.mark.parametrize("fails", [False, True], ids=["ok", "request fails"])
async def test_the_key_is_not_shown(
    fails: bool,
    load: Load,
    sdk: FakeSDK,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
):
    caplog.set_level(logging.DEBUG)
    if fails:
        sdk.answers = iter([ConnectionError("no route")])
    agent = load("agent")
    conv = await run(agent.v1)
    assert sdk.keys == [KEY]
    # A failed request is a crashed run, not a wrong answer.
    assert conv.errored == fails
    printed = capfd.readouterr()
    shown = [conv.to_json(), repr(agent.v1), repr(vars(agent)), printed.out, printed.err]
    shown += [caplog.handler.format(record) for record in caplog.records]
    for line in shown:
        assert KEY not in line
