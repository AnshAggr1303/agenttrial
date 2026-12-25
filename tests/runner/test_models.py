from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from agenttrial.runner.models import RunResults, TestRuns

NOW = datetime(2026, 12, 25, 14, 2, tzinfo=UTC)
FIELDS: dict[str, Any] = {
    "run_id": "r",
    "started_at": NOW,
    "finished_at": NOW,
    "old_version": "v1",
    "new_version": "v2",
    "tests": {"a": TestRuns(test_id="a", old=[], new=[])},
    "total_cost_usd": 0.0,
    "stopped_reason": None,
}


@pytest.mark.parametrize(
    "change",
    [
        {"surprise": 1},
        {"started_at": datetime(2026, 12, 25)},
        {"stopped_reason": "tired"},
        {"total_cost_usd": -1.0},
    ],
)
def test_bad_results_are_rejected(change: dict[str, Any]):
    RunResults(**FIELDS)
    with pytest.raises(ValidationError):
        RunResults(**{**FIELDS, **change})
