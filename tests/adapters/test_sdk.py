import logging
from typing import Any

import pytest

from agenttrial import Conversation, agent, record_usage, tool


@agent(version="v1")
def echo(messages: list[dict[str, Any]]) -> str:
    return messages[-1]["text"] if messages else "empty"


async def test_self_and_cls_are_not_recorded():
    class Api:
        def __repr__(self) -> str:
            return "Api(key=secret)"

        @tool
        def check(self, txn_id: str) -> str:
            return txn_id

        @classmethod
        @tool
        def build(cls, size: int) -> int:
            return size

    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        Api().check("T1")
        Api.build(2)
        return "done"

    conv = await bot.run([])
    assert [call.args for call in conv.turns[-1].tool_calls] == [{"txn_id": "T1"}, {"size": 2}]


async def test_wrong_arguments_are_recorded_as_far_as_they_can_be():
    @tool
    def check(txn_id: str, amount: int) -> None: ...

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        wrong: Any = check
        with pytest.raises(TypeError):
            wrong("T1", other=2)
        return "done"

    conv = await bot.run([])
    assert conv.turns[-1].tool_calls[0].args == {"txn_id": "T1", "other": 2}


async def test_a_failure_while_binding_only_logs_its_type(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    @tool
    def check(txn_id: str) -> str:
        return txn_id

    def broken(func: object) -> None:
        raise RuntimeError("secret")

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        with monkeypatch.context() as patch:
            patch.setattr("inspect.signature", broken)
            return check("T1")

    with caplog.at_level(logging.WARNING, logger="agenttrial"):
        conv = await bot.run([])
    assert conv.turns[-1].text == "T1"
    assert conv.turns[-1].tool_calls[0].args == {}
    assert "RuntimeError" in caplog.text
    assert "secret" not in caplog.text


async def test_history_with_agent_turns_and_extra_keys():
    seen: list[dict[str, Any]] = []

    @agent(version="v1")
    async def bot(messages: list[dict[str, Any]]) -> str:
        seen.extend(messages)
        return "done"

    messages = [
        {"role": "user", "text": "Hi", "id": 7},
        {"role": "agent", "text": "Hello"},
        {"role": "user", "text": "Refund"},
    ]
    conv = await bot.run(messages)
    assert seen == messages
    assert [turn.role for turn in conv.turns] == ["user", "agent", "user", "agent"]


async def test_empty_input():
    conv = await echo.run([])
    assert [(turn.role, turn.text) for turn in conv.turns] == [("agent", "empty")]


@pytest.mark.parametrize(
    "options", [{"run_index": -1}, {"run_index": True}, {"run_index": 1.5}, {"test_id": 3}]
)
async def test_invalid_run_values_raise_before_the_agent_is_called(options: dict[str, Any]):
    calls: list[object] = []

    @agent(version="v1")
    def bot(messages: list[dict[str, Any]]) -> str:
        calls.append(messages)
        return "done"

    with pytest.raises(ValueError):
        await bot.run([], **options)
    assert calls == []


async def test_direct_call_of_an_agent_inside_a_run_belongs_to_the_outer_run():
    @tool
    def check() -> None: ...

    @agent(version="b")
    def inner(messages: list[dict[str, Any]]) -> str:
        check()
        record_usage(input_tokens=1)
        return "inner"

    @agent(version="a")
    async def outer(messages: list[dict[str, Any]]) -> str:
        return inner(messages)

    conv = await outer.run([])
    assert conv.tool_path == ["check"]
    assert conv.total_tokens == 1


async def test_lone_surrogates_are_replaced():
    conv = await echo.run([{"role": "user", "text": "a\ud800"}], test_id="t\udfff")
    assert [turn.text for turn in conv.turns] == ["a\ufffd", "a\ufffd"]
    assert conv.test_id == "t\ufffd"
    assert Conversation.from_json(conv.to_json()) == conv
