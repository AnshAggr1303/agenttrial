"""Compare the old and the new PayEase bot. A stopgap until AgentTrial has a CLI."""

from __future__ import annotations

import asyncio
from pathlib import Path

import agent

from agenttrial import decide, diff_paths, load_suite, run_suite, score_results


async def main() -> None:
    suite = load_suite(Path(__file__).parent / "tests.yaml")
    results = await run_suite(suite, old=agent.v1, new=agent.v2)
    scores = await score_results(results, suite)
    verdict = decide(results, scores)
    diffs = diff_paths(results)

    if agent.BRAIN == "simulated":
        print("PayEase demo, simulated brain (not a real LLM; tokens and costs are made up)")
    else:
        print("PayEase demo, real brain (Claude through the Anthropic API)")
    print(f"old: {results.old_version}   new: {results.new_version}\n")

    id_width = max(map(len, verdict.tests))
    path_width = max(len(diff.summary) for diff in diffs.values())
    for test_id, test in verdict.tests.items():
        old, new = (f"{side.passes}/{side.valid_runs}" for side in (test.old, test.new))
        cost = "n/a" if test.cost_change is None else f"{test.cost_change:+.0%}"
        print(
            f"{test_id:<{id_width}}  {test.label:<17}  {old:>5} -> {new:<5}  "
            f"path: {diffs[test_id].summary:<{path_width}}  cost {cost}"
        )

    runs = [run for test in results.tests.values() for run in (*test.old, *test.new)]
    # The type only: the message could quote a request.
    crashes = [str(run.outcome.error).split(":")[0] for run in runs if run.errored]
    if crashes:
        print(f"\n{len(crashes)} of {len(runs)} runs crashed, the first with {crashes[0]}.")
    print(f"\nRuns saved in .agenttrial/runs/{results.run_id}")


if __name__ == "__main__":
    asyncio.run(main())
