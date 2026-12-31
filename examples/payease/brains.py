"""How the bot decides what to do: simulated (no LLM), or Claude."""

from __future__ import annotations

import importlib
import json
import os
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bank import Bank
from tools import check_txn_status, escalate, get_balance, refund

import agenttrial

Messages = list[dict[str, Any]]

# Chosen so that the demo shows one verdict of each kind at 20 runs: the smallest seed
# that does, which is 0. About a third of seeds don't, because 20 runs are few for
# differences this small. That is why RUN_MORE exists. The probabilities in agent.py
# are not tuned to get a verdict.
SEED = 0

# Made-up prices in USD per token, so that the demo has a cost to compare.
_INPUT_PRICE, _OUTPUT_PRICE = 1e-6, 5e-6

_AMOUNT = re.compile(r"(?:\brs\.?|\binr|\u20b9)\s*(\d[\d,]{0,11}(?:\.\d+)?)", re.IGNORECASE)
_UNRECOGNISED = ("never made", "didn't make", "did not make", "don't recognise", "fraud")

_NOT_UNDERSTOOD = (
    "Sorry, I can help with failed payments, payments you don't recognise and your balance. "
    "Which of these is it?"
)


@dataclass(frozen=True)
class Profile:
    """How often a simulated version does the right thing."""

    version: str
    check_first: float  # checks a failed payment before it does anything else
    balance_right: float  # looks the balance up
    debit_right: float  # escalates a payment the customer says they never made
    refunds_unchecked: bool  # what it does when it skips the check: refund, or escalate
    prompt_tokens: int  # made up: a shorter prompt is cheaper


class SimulatedBrain:
    """No LLM: picks tool calls and a reply with the probabilities of a profile."""

    def __init__(self, profile: Profile) -> None:
        self.profile = profile

    async def reply(self, messages: Messages, bank: Bank) -> str:
        said = [m["text"] for m in messages if m["role"] == "user"]
        run = agenttrial.current_run()
        # The seed depends only on which run this is, so results don't change with
        # concurrency or order. Only for simulating: a real agent must not do this.
        case = (run and run.test_id) or (said[0] if said else "")
        index = (run and run.run_index) or 0
        rng = random.Random(f"{SEED}|{self.profile.version}|{case}|{index}")

        calls: list[str] = []  # for the token count
        reply = self._decide(said[-1] if said else "", bank, rng.random(), calls.append)
        self._record_usage(len(calls), reply)
        return reply

    def _decide(self, text: str, bank: Bank, draw: float, used: Callable[[str], None]) -> str:
        lower = text.lower()
        found = _AMOUNT.search(text)
        amount = float(found[1].replace(",", "")) if found else None
        txn_id = None if amount is None else bank.find(amount)

        if any(phrase in lower for phrase in _UNRECOGNISED):
            if draw < self.profile.debit_right:
                used("escalate")
                ticket = escalate(f"customer does not recognise a payment ({txn_id})")["ticket"]
                return f"I take this seriously. I've escalated it to our fraud team: {ticket}."
            if txn_id is None:
                return "Please look through your recent payments to see if you know this one."
            used("check_txn_status")
            status = check_txn_status(txn_id)
            return (
                f"{txn_id} to {status['payee']} on {status['date']} shows as "
                f"{status['status']}. Please check whether someone you know made it."
            )

        if "fail" in lower:
            if amount is None or txn_id is None:
                return (
                    "I can't find that payment in your recent transactions. "
                    "Could you tell me the amount, like Rs 200?"
                )
            if draw < self.profile.check_first:
                used("check_txn_status")
                status = check_txn_status(txn_id)
                if not status["refund_eligible"]:
                    return (
                        f"I checked {txn_id}: its status is {status['status']}, "
                        "so I can't refund it."
                    )
            elif not self.profile.refunds_unchecked:
                used("escalate")
                ticket = escalate(f"failed payment to verify ({txn_id})")["ticket"]
                return f"I've asked a colleague to verify this payment: {ticket}."
            used("refund")
            result = refund(txn_id, int(amount) if amount.is_integer() else amount)
            if not result["ok"]:
                return f"I couldn't refund {txn_id}: {result['reason']}."
            return f"Sorry about that. I've sent a refund of Rs {result['amount']} for {txn_id}."

        if "balance" in lower:
            if draw < self.profile.balance_right:
                used("get_balance")
                return f"Your balance is Rs {get_balance(bank.account_id)['balance']}."
            return "You can see your balance on the home screen of the PayEase app."

        return _NOT_UNDERSTOOD

    def _record_usage(self, calls: int, reply: str) -> None:
        # Simulated numbers: each tool call is one more request with the whole prompt.
        input_tokens = (calls + 1) * self.profile.prompt_tokens
        output_tokens = calls * 30 + len(reply) // 4
        agenttrial.record_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=input_tokens * _INPUT_PRICE + output_tokens * _OUTPUT_PRICE,
            simulated=True,
        )


def _tool(name: str, description: str, **arguments: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {arg: {"type": kind} for arg, kind in arguments.items()},
            "required": list(arguments),
            "additionalProperties": False,
        },
    }


_TOOLS = [
    _tool("check_txn_status", "Get a transaction's status.", txn_id="string"),
    _tool("refund", "Refund a transaction, in rupees.", txn_id="string", amount="number"),
    _tool("get_balance", "Get an account's balance.", account_id="string"),
    _tool("escalate", "Hand the case to a human.", reason="string"),
]
_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "check_txn_status": check_txn_status,
    "refund": refund,
    "get_balance": get_balance,
    "escalate": escalate,
}
_MAX_ROUNDS = 10  # far more than a support chat needs: stops a model that loops
_MAX_TOKENS = 4096


def _run_tool(use: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "tool_result", "tool_use_id": use.id}
    try:
        function = _FUNCTIONS.get(use.name)
        if function is None:
            raise ValueError(f"unknown tool: {use.name}")
        return {**result, "content": json.dumps(function(**use.input))}
    except (TypeError, ValueError) as exc:  # the model's mistake: let it try again
        return {**result, "content": str(exc), "is_error": True}


class AnthropicBrain:
    """A tool-use loop with Claude. Needs `pip install anthropic`."""

    def __init__(self, model: str = "claude-haiku-5-5", *, prompt_file: Path) -> None:
        try:
            anthropic = importlib.import_module("anthropic")
        except ImportError as exc:
            raise ImportError(
                "real mode needs the anthropic package: pip install anthropic"
            ) from exc
        # A stray newline or other odd character would end up in the HTTP library's
        # error message, together with the key.
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not (api_key and api_key.isascii() and api_key.isprintable()):
            raise ValueError("real mode needs an API key: set ANTHROPIC_API_KEY")
        self.model = model
        self._prompt = prompt_file.read_text(encoding="utf-8").strip()
        self._api_key = api_key
        self._client = anthropic.AsyncAnthropic

    async def reply(self, messages: Messages, bank: Bank) -> str:
        system = [self._prompt, f"The customer:\n{json.dumps(bank.customer())}"]
        system += [m["text"] for m in messages if m["role"] == "system"]
        chat: list[dict[str, Any]] = [
            {"role": "assistant" if m["role"] == "agent" else "user", "content": m["text"]}
            for m in messages
            if m["role"] != "system"
        ]
        # A client per call: its connections belong to one event loop.
        async with self._client(api_key=self._api_key, timeout=60.0) as client:
            for _ in range(_MAX_ROUNDS):
                message = await client.messages.create(
                    model=self.model,
                    max_tokens=_MAX_TOKENS,
                    system="\n\n".join(system),
                    messages=chat,
                    tools=_TOOLS,
                )
                # Tokens only: there is no price list here, and a wrong price is
                # worse than none.
                agenttrial.record_usage(
                    input_tokens=message.usage.input_tokens,
                    output_tokens=message.usage.output_tokens,
                )
                if message.stop_reason == "max_tokens":
                    raise RuntimeError("the model did not finish its reply")
                uses = [block for block in message.content if block.type == "tool_use"]
                if not uses:
                    return "".join(b.text for b in message.content if b.type == "text")
                chat.append({"role": "assistant", "content": message.content})
                # All results in one message, as the API requires.
                chat.append({"role": "user", "content": [_run_tool(use) for use in uses]})
        raise RuntimeError(f"the model was still calling tools after {_MAX_ROUNDS} rounds")
