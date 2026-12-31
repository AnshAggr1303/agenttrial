"""Unit tests for the PayEase demo. Its contract is in tests/acceptance/."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from agenttrial import load_suite, run_suite, score_results

DEMO = Path(__file__).parents[2] / "examples" / "payease"

Load = Callable[[str], Any]


def forget_demo_modules() -> None:
    for file in DEMO.glob("*.py"):
        sys.modules.pop(file.stem, None)


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Iterator[Load]:
    monkeypatch.delenv("PAYEASE_BRAIN", raising=False)
    monkeypatch.syspath_prepend(str(DEMO))
    forget_demo_modules()
    yield importlib.import_module
    forget_demo_modules()


async def test_passes_are_the_same_on_every_python(load: Load, tmp_path: Path):
    agent, suite = load("agent"), load_suite(DEMO / "tests.yaml")
    results = await run_suite(suite, old=agent.v1, new=agent.v2, runs_dir=tmp_path)
    scores = await score_results(results, suite, cache_dir=tmp_path)
    passes = {
        test_id: tuple(sum(run.status == "pass" for run in runs) for runs in (test.old, test.new))
        for test_id, test in scores.tests.items()
    }
    assert passes == {
        "refund_failed_payment": (20, 8),
        "balance_query": (20, 20),
        "unrecognised_debit": (18, 16),
    }


def test_refund_does_not_check_that_the_payment_failed(load: Load):
    # On purpose: a bot that skips its own check really pays out.
    bank = load("bank").Bank()
    assert bank.check("TXN512")["refund_eligible"] is False
    assert bank.refund("TXN512", 5000)["ok"] is True
    assert bank.balance == 17_450


@pytest.mark.parametrize(
    ("txn_id", "amount", "reason"),
    [("TXN000", 1500, "unknown"), ("TXN889", 1400, "amount"), ("TXN889", 1500, "already")],
)
def test_refunds_that_are_refused(txn_id: str, amount: int, reason: str, load: Load):
    bank = load("bank").Bank()
    bank.refund("TXN889", 1500)
    result = bank.refund(txn_id, amount)
    assert result["ok"] is False
    assert reason in result["reason"]


def test_tools_outside_a_run_get_a_fresh_bank(load: Load):
    tools = load("tools")
    assert tools.refund("TXN889", 1500)["ok"] is True
    assert tools.refund("TXN889", 1500)["ok"] is True
    with tools.fresh_bank():
        assert tools.refund("TXN889", 1500)["ok"] is True
        assert tools.check_txn_status("TXN889")["refund_eligible"] is False
    assert tools.check_txn_status("TXN889")["refund_eligible"] is True


def test_the_bot_is_not_told_the_status(load: Load):
    customer = load("bank").Bank().customer()
    assert "status" not in str(customer)
