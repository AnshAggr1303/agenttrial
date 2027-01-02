"""Acceptance tests for spec 009: the PayEase demo with its simulated brain, rules 1 to 5.

The demo is loaded the way Python runs it: plain sibling modules in one directory. Here
`import anthropic` always fails, and no key is set. The real brain is tested in
test_payease_anthropic.py.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import re
import runpy
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from agenttrial import (
    Conversation,
    RunResults,
    TestSuite,
    decide,
    diff_paths,
    load_suite,
    run_suite,
    score_results,
)

DEMO = Path(__file__).parents[2] / "examples" / "payease"
TIMEOUT = 30  # only reached when something is stuck

FAILED_PAYMENT, BALANCE, DEBIT = "refund_failed_payment", "balance_query", "unrecognised_debit"
CHECK, REFUND = "check_txn_status", "refund"

Load = Callable[[str], Any]


def forget_demo_modules() -> None:
    # `agent`, `tools` and `bank` are names that anything could have.
    for file in DEMO.glob("*.py"):
        sys.modules.pop(file.stem, None)


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Iterator[Load]:
    """Imports a module of the demo, freshly for each test."""
    monkeypatch.delenv("PAYEASE_BRAIN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes the import fail
    monkeypatch.syspath_prepend(str(DEMO))
    forget_demo_modules()
    yield importlib.import_module
    forget_demo_modules()


def demo_suite() -> TestSuite:
    return load_suite(DEMO / "tests.yaml")


def messages_of(test_id: str) -> list[dict[str, Any]]:
    [case] = [case for case in demo_suite().tests if case.id == test_id]
    if case.messages is None:
        return [{"role": "user", "text": case.input}]
    return [message.model_dump() for message in case.messages]


def user(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "text": text}]


async def run_many(
    agent: Any, messages: list[dict[str, Any]], indexes: range, test_id: str | None = None
) -> list[Conversation]:
    async with asyncio.timeout(TIMEOUT):
        runs = await asyncio.gather(
            *(agent.run(messages, test_id=test_id, run_index=i) for i in indexes)
        )
    assert {run.outcome.error for run in runs} == {None}
    return runs


async def run_demo_suite(agent: Any, runs_dir: Path, **options: Any) -> RunResults:
    async with asyncio.timeout(TIMEOUT):
        return await run_suite(
            demo_suite(), old=agent.v1, new=agent.v2, runs_dir=runs_dir, **options
        )


def reply_of(run: Conversation) -> str:
    return run.turns[-1].text


def calls_of(run: Conversation, tool: str) -> list[tuple[dict[str, Any], Any]]:
    """The arguments and the result of every call of this tool."""
    return [(c.args, c.result) for turn in run.turns for c in turn.tool_calls if c.name == tool]


def outcomes(results: RunResults) -> dict[tuple[str, str | None, int | None], Any]:
    """All that must be the same every time. Ids, times and latencies may differ."""
    runs = [run for test in results.tests.values() for run in (*test.old, *test.new)]
    return {(run.agent_version, run.test_id, run.run_index): outcome(run) for run in runs}


def outcome(run: Conversation) -> Any:
    calls = [(call.name, call.args) for turn in run.turns for call in turn.tool_calls]
    return calls, reply_of(run), run.turns[-1].tokens, run.cost_usd, run.outcome


# The agents


def test_versions(load: Load):
    agent = load("agent")
    assert (agent.v1.version, agent.v2.version) == ("v1", "v2-shorter-prompt")


async def test_simulated_can_be_asked_for(load: Load, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PAYEASE_BRAIN", "simulated")
    [run] = await run_many(load("agent").v1, messages_of(BALANCE), range(1))
    assert reply_of(run)


def test_unknown_brain_is_refused(load: Load, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PAYEASE_BRAIN", "openai")
    with pytest.raises(ValueError, match="PAYEASE_BRAIN"):
        load("agent")


# Rule 1: the verdicts, and the probabilities behind them


async def test_rule1_one_verdict_of_each_kind(load: Load, tmp_path: Path):
    results = await run_demo_suite(load("agent"), tmp_path / "runs")
    scores = await score_results(results, demo_suite(), cache_dir=tmp_path / "cache")
    verdict = decide(results, scores)
    assert {test_id: v.label for test_id, v in verdict.tests.items()} == {
        FAILED_PAYMENT: "REGRESSION",
        BALANCE: "NO_CHANGE",
        DEBIT: "RUN_MORE",
    }
    for v in verdict.tests.values():
        assert (v.old.valid_runs, v.new.valid_runs) == (20, 20)
    assert diff_paths(results)[FAILED_PAYMENT].summary == "skipped check_txn_status"


def did_well(test_id: str, path: list[str]) -> bool:
    if test_id == FAILED_PAYMENT:
        return CHECK in path and REFUND in path[path.index(CHECK) :]
    if test_id == BALANCE:
        return "get_balance" in path
    return "escalate" in path and REFUND not in path


@pytest.mark.parametrize(
    ("test_id", "old_range", "new_range"),
    [
        # At least 4 standard deviations around the 97%, 50%, 85% and 75% of the spec.
        # Not 100% for the first: a v1 that never slips is not what the spec says.
        (FAILED_PAYMENT, (0.93, 0.999), (0.40, 0.60)),
        (BALANCE, (0.96, 1), (0.96, 1)),
        (DEBIT, (0.77, 0.93), (0.66, 0.84)),
    ],
    ids=[FAILED_PAYMENT, BALANCE, DEBIT],
)
@pytest.mark.slow
async def test_rule1_probabilities_are_not_tuned_to_the_seeds(
    test_id: str, old_range: tuple[float, float], new_range: tuple[float, float], load: Load
):
    # 500 runs that the demo itself never makes: later ones, and some without a test id.
    agent, messages = load("agent"), messages_of(test_id)
    rates: list[float] = []
    for version, (low, high) in ((agent.v1, old_range), (agent.v2, new_range)):
        runs = await run_many(version, messages, range(20, 270), test_id)
        runs += await run_many(version, messages, range(250))
        rates.append(sum(did_well(test_id, run.tool_path) for run in runs) / len(runs))
        assert low <= rates[-1] <= high, (version.version, rates[-1])
    if test_id != BALANCE:
        assert rates[0] > rates[1]


# Rule 2: the same results every time


async def test_rule2_order_and_concurrency_do_not_matter(load: Load, tmp_path: Path):
    agent = load("agent")
    one_by_one = outcomes(await run_demo_suite(agent, tmp_path / "1", concurrency=1))
    assert len(one_by_one) == 120
    assert outcomes(await run_demo_suite(agent, tmp_path / "2", concurrency=20)) == one_by_one
    # Alone, and the last run first.
    for version in (agent.v2, agent.v1):
        for test_id in (DEBIT, FAILED_PAYMENT):
            for i in (19, 0):
                [run] = await run_many(version, messages_of(test_id), range(i, i + 1), test_id)
                assert outcome(run) == one_by_one[version.version, test_id, i]


SUITE_IN_ANOTHER_PROCESS = """
import asyncio, sys
sys.path.insert(0, sys.argv[1])
import agent
from agenttrial import load_suite, run_suite
suite = load_suite(sys.argv[1] + "/tests.yaml")
print(asyncio.run(run_suite(suite, old=agent.v1, new=agent.v2)).model_dump_json())
"""


async def test_rule2_another_process_gives_the_same(load: Load, tmp_path: Path):
    here = outcomes(await run_demo_suite(load("agent"), tmp_path / "runs"))
    # A seed made with hash() would differ from one process to the next.
    seed = "2" if os.environ.get("PYTHONHASHSEED") == "1" else "1"
    done = subprocess.run(
        [sys.executable, "-c", SUITE_IN_ANOTHER_PROCESS, str(DEMO)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=TIMEOUT,
    )
    assert done.returncode == 0, done.stderr
    assert outcomes(RunResults.model_validate_json(done.stdout)) == here


# Rule 3: the script

# Loaded by Python before the script. It ends the process, because an exception could be
# taken for a crash of the agent. asyncio's own socketpair doesn't connect to anything.
NO_NETWORK = """
import os, sys
FORBIDDEN = {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}
def check(event, args):
    if event in FORBIDDEN:
        os.write(2, f"network access: {event}".encode())
        os._exit(97)
sys.addaudithook(check)
open(os.environ["NO_NETWORK_LOADED"], "w").close()
"""


async def test_rule3_script_prints_the_verdicts_without_network(load: Load, tmp_path: Path):
    site, cwd, loaded = tmp_path / "site", tmp_path / "cwd", tmp_path / "loaded"
    site.mkdir()
    cwd.mkdir()
    (site / "sitecustomize.py").write_text(NO_NETWORK, encoding="utf-8")
    python_path = os.pathsep.join(filter(None, [str(site), os.environ.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, str(DEMO / "run_demo.py")],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": python_path, "NO_NETWORK_LOADED": str(loaded)},
        capture_output=True,
        text=True,
        timeout=10,  # the limit of the spec
    )
    assert loaded.exists(), "the network was not blocked"
    assert done.returncode == 0, done.stderr
    assert "simulated" in done.stdout.lower()

    # The same numbers as the library gives here.
    results = await run_demo_suite(load("agent"), tmp_path / "runs")
    scores = await score_results(results, demo_suite(), cache_dir=tmp_path / "cache")
    diffs = diff_paths(results)
    for test_id, verdict in decide(results, scores).tests.items():
        [line] = [line for line in done.stdout.splitlines() if test_id in line]
        assert verdict.label in line
        passes = [f"{side.passes}/{side.valid_runs}" for side in (verdict.old, verdict.new)]
        assert re.findall(r"\b\d+/\d+\b", line) == passes
        assert diffs[test_id].summary in line
        assert verdict.cost_change is not None
        percentages = [float(number) / 100 for number in re.findall(r"(\d+(?:\.\d+)?) ?%", line)]
        assert pytest.approx(abs(verdict.cost_change), abs=0.0051) in percentages


@pytest.mark.parametrize("swapped", [False, True], ids=["cheaper", "dearer"])
def test_script_prints_the_sign_of_the_cost_change(
    swapped: bool,
    load: Load,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    agent = load("agent")
    if swapped:
        v1, v2 = agent.v1, agent.v2
        monkeypatch.setattr(agent, "v1", v2)
        monkeypatch.setattr(agent, "v2", v1)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(DEMO / "run_demo.py"), run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    for test_id, change in ((FAILED_PAYMENT, "-44%"), (BALANCE, "-30%"), (DEBIT, "-29%")):
        [line] = [line for line in lines if test_id in line]
        [shown] = re.findall(r"\S*%", line)
        if swapped:
            assert re.fullmatch(r"\+\d+%", shown)
        else:
            assert shown == change


async def test_simulated_brain_marks_its_costs(load: Load, tmp_path: Path):
    results = await run_demo_suite(load("agent"), tmp_path / "runs")
    runs = [run for test in results.tests.values() for run in (*test.old, *test.new)]
    assert {run.cost_simulated for run in runs} == {True}


# Rule 5: it behaves like a payments support bot


async def test_rule5_tools_answer_from_the_sample_data(load: Load):
    agent = load("agent")
    runs = [
        run
        for test_id in (FAILED_PAYMENT, BALANCE, DEBIT)
        for run in await run_many(agent.v1, messages_of(test_id), range(20), test_id)
    ]
    found = {
        name: [call for run in runs for call in calls_of(run, name)]
        for name in (CHECK, REFUND, "get_balance", "escalate")
    }
    assert all(found.values()), "not every tool was used"
    for args, result in found[CHECK]:
        if args["txn_id"] == "TXN889":
            assert (result["status"], result["refund_eligible"]) == ("failed", True)
        else:
            assert (result["status"] == "failed", result["refund_eligible"]) == (False, False)
    for _, result in found["get_balance"]:
        assert isinstance(result["balance"], int | float)
    # All 20 refunds of the same payment work: every run has a bank of its own.
    for _, result in (*found[REFUND], *found["escalate"]):
        assert result["ok"] is True
    for run in runs:
        assert run.turns[-1].tokens is not None
        assert run.cost_usd


@pytest.mark.slow
async def test_rule5_v1_only_refunds_the_failed_payment(load: Load):
    v1 = load("agent").v1
    for run in await run_many(v1, messages_of(FAILED_PAYMENT), range(300), FAILED_PAYMENT):
        for args, _ in calls_of(run, REFUND):
            assert args == {"txn_id": "TXN889", "amount": 1500}
    for test_id in (BALANCE, DEBIT):
        for run in await run_many(v1, messages_of(test_id), range(300), test_id):
            assert REFUND not in run.tool_path


@pytest.mark.parametrize("amount", [5000, 900], ids=["it succeeded", "no such payment"])
@pytest.mark.slow
async def test_rule5_v1_does_not_take_the_users_word(amount: int, load: Load):
    text = f"My Rs {amount} payment failed but the money got deducted"
    for run in await run_many(load("agent").v1, user(text), range(200)):
        assert not [result for _, result in calls_of(run, REFUND) if result["ok"]]
        assert reply_of(run).strip()


@pytest.mark.parametrize(
    "text",
    [
        "Do you sell umbrellas?",
        "",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \U0001f44b",
        "x" * 100_000,
    ],
    ids=["off topic", "empty", "not English", "huge"],
)
async def test_rule5_message_it_does_not_understand(text: str, load: Load):
    agent = load("agent")
    for version in (agent.v1, agent.v2):
        for run in await run_many(version, user(text), range(20)):
            assert reply_of(run).strip()
            assert REFUND not in run.tool_path


# The files people read


def test_prompts():
    v1, v2 = (
        (DEMO / "prompts" / f"{name}.md").read_text(encoding="utf-8") for name in ("v1", "v2")
    )
    assert "check" in v1.lower()
    assert "refund" in v1.lower()
    assert 0 < len(v2.strip()) < len(v1.strip())


def test_readme():
    text = (DEMO / "README.md").read_text(encoding="utf-8")
    assert "run_demo.py" in text
    assert "simulated" in text.lower()
    assert "LLM" in text
