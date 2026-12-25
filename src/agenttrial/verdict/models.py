"""What `decide` gives back (spec 006): one verdict per test, and the suite's summary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, model_validator

Label = Literal["REGRESSION", "IMPROVEMENT", "NO_CHANGE", "RUN_MORE", "INSUFFICIENT_DATA"]
Correction = Literal["bonferroni", "none"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VersionStats(_Model):
    """One version's runs of one test. None: there is nothing to compute it from."""

    passes: int
    valid_runs: int  # passed or failed
    errors: int  # never part of a rate or a mean
    unjudged: int  # those of the errors that passed their checks: the judge errored
    pass_rate: float | None
    pass_at_k: float | None
    error_rate: float | None
    mean_cost_usd: float | None
    mean_latency_ms: float | None
    mean_tool_calls: float | None


class TestVerdict(_Model):
    __test__: ClassVar[bool] = False  # stops pytest collecting it because of its name

    test_id: str
    label: Label
    reason: str  # one line of plain English
    old: VersionStats
    new: VersionStats
    diff: float | None  # new pass rate minus old
    ci_low: float | None  # the interval of diff at the confidence asked for
    ci_high: float | None
    adjusted_ci_low: float | None  # at the level corrected for the number of tests
    adjusted_ci_high: float | None
    runs_needed: int | None  # per version, for RUN_MORE only
    cost_change: float | None  # new mean against old, as a fraction of old
    latency_change: float | None
    tool_calls_change: float | None
    error_warning: bool


def summarize(tests: Mapping[str, TestVerdict]) -> dict[str, Any]:
    """The fields of a SuiteVerdict that follow from its tests."""
    counts: dict[Label, int] = dict.fromkeys(get_args(Label), 0)
    for verdict in tests.values():
        counts[verdict.label] += 1
    return {
        "counts": counts,
        "has_regression": counts["REGRESSION"] > 0,
        "has_run_more": counts["RUN_MORE"] > 0,
        "has_insufficient_data": counts["INSUFFICIENT_DATA"] > 0,
    }


class SuiteVerdict(_Model):
    tests: dict[str, TestVerdict]  # by test id
    counts: dict[Label, int]  # every label, also those at 0
    has_regression: bool
    has_run_more: bool
    has_insufficient_data: bool
    confidence: float
    margin: float
    min_valid_runs: int
    k: int
    correction: Correction

    @model_validator(mode="after")
    def _summary_matches_tests(self) -> Self:
        # CI may fail a build on has_regression: it must never contradict the tests.
        for name, value in summarize(self.tests).items():
            if getattr(self, name) != value:
                raise ValueError(f"{name} does not match the tests")
        return self
