"""The pure function behind the warning, where the acceptance tests don't reach."""

from typing import Any

from agenttrial.cli.report import identical_behavior
from agenttrial.format import Conversation, Outcome, ToolCall, Turn
from agenttrial.runner import RunResults
from agenttrial.runner import TestRuns as Runs


def run(index: int, *replies: str, args: dict[str, Any] | None = None) -> Conversation:
    calls = [] if args is None else [ToolCall(name="pay", args=args)]
    turns = [Turn(role="user", text="hi")]
    turns += [Turn(role="agent", text=reply, tool_calls=calls) for reply in replies]
    return Conversation(
        id=f"c{index}",
        agent_version="v",
        run_index=index,
        turns=turns,
        outcome=Outcome(ended_by="agent"),
    )


def identical(old: list[Conversation], new: list[Conversation]) -> bool:
    tests = {"t": Runs(test_id="t", old=old, new=new)}
    results = RunResults.model_construct(tests=tests)  # nothing else of it is read
    return identical_behavior(results)


def test_nothing_to_compare():
    assert not identical([], [])
    assert not identical([run(0, "a")], [])


def test_runs_are_paired_by_number_not_by_position():
    # After Ctrl+C either side can lack any run.
    assert identical([run(1, "b"), run(2, "c")], [run(0, "a"), run(2, "c")])


def test_every_reply_counts():
    assert not identical([run(0, "a", "b")], [run(0, "a", "c")])


def test_order_of_argument_names_does_not_count():
    old, new = run(0, "a", args={"x": 1, "y": 2}), run(0, "a", args={"y": 2, "x": 1})
    assert identical([old], [new])


def test_argument_types_count():
    assert not identical([run(0, "a", args={"x": 1})], [run(0, "a", args={"x": True})])
