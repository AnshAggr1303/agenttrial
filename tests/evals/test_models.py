from typing import Any

import pytest
from pydantic import ValidationError

from agenttrial.evals.models import CheckResult, JudgeResult, ScoreReport


@pytest.mark.parametrize(
    "data",
    [
        {"passed": 1, "reason": "ok"},
        {"passed": "yes", "reason": "ok"},
        {"passed": True, "reason": b"ok"},
        {"passed": True},
        {"passed": True, "reason": "ok", "score": 5},
    ],
)
def test_judge_result_is_strict(data: dict[str, Any]):
    with pytest.raises(ValidationError):
        JudgeResult.model_validate(data)


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        CheckResult.model_validate({"name": "args", "passed": True, "reason": ""})


def test_judge_counts_cannot_be_negative():
    with pytest.raises(ValidationError):
        ScoreReport(tests={}, judge_calls=-1, judge_cache_hits=0)
