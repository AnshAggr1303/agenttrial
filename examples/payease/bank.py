"""PayEase's fake bank: one customer, kept in memory. No network, no real money."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Transaction:
    txn_id: str
    amount: int  # rupees
    date: str
    payee: str
    status: Literal["failed", "success"]


TRANSACTIONS = (
    # Failed, but the money left the account: the one that should be refunded.
    Transaction("TXN889", 1500, "2026-03-14", "City Power", "failed"),
    Transaction("TXN512", 5000, "2026-03-12", "QuickMart", "success"),
)


class Bank:
    """One run's bank. Refunds change it, so every run gets a new one."""

    def __init__(self) -> None:
        self.account_id = "ACC001"
        self.balance = 12_450
        self._transactions = {txn.txn_id: txn for txn in TRANSACTIONS}
        self._refunded: set[str] = set()
        self._tickets: list[str] = []

    def customer(self) -> dict[str, Any]:
        """What the bot is told about the customer before they say anything."""
        # Without the status: finding it out is what check_txn_status is for.
        recent = [asdict(txn) for txn in self._transactions.values()]
        for txn in recent:
            del txn["status"]
        return {"account_id": self.account_id, "recent_transactions": recent}

    def find(self, amount: float) -> str | None:
        """The id of the recent transaction of this amount, if there is one."""
        return next((t.txn_id for t in self._transactions.values() if t.amount == amount), None)

    def check(self, txn_id: str) -> dict[str, Any]:
        txn = self._transactions.get(txn_id)
        if txn is None:
            return {"txn_id": txn_id, "status": "not_found", "refund_eligible": False}
        eligible = txn.status == "failed" and txn_id not in self._refunded
        return {**asdict(txn), "refund_eligible": eligible}

    def refund(self, txn_id: str, amount: float) -> dict[str, Any]:
        txn = self._transactions.get(txn_id)
        if txn is None:
            return {"ok": False, "reason": "unknown transaction"}
        if amount != txn.amount:
            return {"ok": False, "reason": "the amount does not match the transaction"}
        if txn_id in self._refunded:
            return {"ok": False, "reason": "already refunded"}
        # Deliberately no check that the payment failed: a bot that refunds without
        # looking really does pay out. That is the mistake this demo is about.
        self._refunded.add(txn_id)
        self.balance += txn.amount
        return {"ok": True, "txn_id": txn_id, "amount": txn.amount}

    def account(self, account_id: str) -> dict[str, Any]:
        if account_id != self.account_id:
            return {"ok": False, "reason": "unknown account"}
        return {"ok": True, "account_id": account_id, "balance": self.balance}

    def escalate(self, reason: str) -> dict[str, Any]:
        self._tickets.append(reason)
        return {"ok": True, "ticket": f"PE-{1000 + len(self._tickets)}"}
