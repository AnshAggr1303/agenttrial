"""What the support bot can do. AgentTrial records every call of an `@agenttrial.tool`."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from bank import Bank

import agenttrial

# A context variable, so that runs going on at the same time each see their own bank.
_bank: ContextVar[Bank] = ContextVar("payease_bank")


@contextmanager
def fresh_bank() -> Iterator[Bank]:
    """A new bank for one agent call, so that no run sees another one's refunds."""
    bank = Bank()
    token = _bank.set(bank)
    try:
        yield bank
    finally:
        _bank.reset(token)


def _current() -> Bank:
    bank = _bank.get(None)
    return Bank() if bank is None else bank  # called outside an agent


@agenttrial.tool
def check_txn_status(txn_id: str) -> dict[str, Any]:
    """The status of a transaction, and whether it can be refunded."""
    return _current().check(txn_id)


@agenttrial.tool
def refund(txn_id: str, amount: float) -> dict[str, Any]:
    """Pay the money of a transaction back to the customer."""
    # A model can send anything. "1500" is a bad call, not a wrong amount.
    if not isinstance(amount, int | float):
        raise TypeError("amount must be a number")
    return _current().refund(txn_id, amount)


@agenttrial.tool
def get_balance(account_id: str) -> dict[str, Any]:
    """The balance of an account, in rupees."""
    return _current().account(account_id)


@agenttrial.tool
def escalate(reason: str) -> dict[str, Any]:
    """Hand the case to a human, for example possible fraud."""
    return _current().escalate(reason)
