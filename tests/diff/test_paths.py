"""What the acceptance tests of spec 007 leave open."""

from __future__ import annotations

from datetime import UTC, datetime

from agenttrial import Conversation, RunResults, TestRuns, diff_paths


def results_of(old: list[str], new: list[str]) -> RunResults:
    """One run per version, calling these tools."""

    def run(version: str, path: list[str]) -> Conversation:
        calls = [{"name": name} for name in path]
        return Conversation.model_validate(
            {
                "id": version,
                "agent_version": version,
                "turns": [{"role": "agent", "tool_calls": calls}],
                "outcome": {"ended_by": "agent"},
            }
        )

    now = datetime.now(UTC)
    return RunResults(
        run_id="r",
        started_at=now,
        finished_at=now,
        old_version="v1",
        new_version="v2",
        tests={"t": TestRuns(test_id="t", old=[run("v1", old)], new=[run("v2", new)])},
        total_cost_usd=0,
        stopped_reason=None,
    )


def test_a_float_subclass_with_its_own_repr_is_a_threshold():
    # numpy's float64 is one: its repr is "np.float64(0.3)".
    class Loud(float):
        def __repr__(self) -> str:
            return "Loud"

    d = diff_paths(results_of(["a"], ["b"]), min_rate_change=Loud(0.3))["t"]
    assert d.summary == "skipped a"


def test_only_tools_in_both_top_paths_can_flip():
    d = diff_paths(results_of(["a", "gone", "b"], ["b", "new", "a"]), min_rate_change=1)["t"]
    assert [line for line in d.notable if line.startswith("now")] == ["now calls b before a"]
