from __future__ import annotations

import math

import pytest

from agenttrial.verdict.decide import _interval, _level
from agenttrial.verdict.models import SuiteVerdict, summarize
from agenttrial.verdict.stats import classify, corrected_confidence


def test_the_corrected_confidence_never_rounds_to_1():
    almost = math.nextafter(1, 0)
    assert corrected_confidence(almost, 1000) == almost
    assert classify(1000, 1000, 0, 1000, confidence=almost, tests=1000) == "REGRESSION"


def test_a_bound_beyond_the_margin_is_not_rounded_onto_it():
    assert _interval((-0.2004, 0.1), 0.95, 0.20) == "95% CI -20.04 to +10"


@pytest.mark.parametrize(
    ("confidence", "text"), [(0.95, "95"), (1 - 0.05 / 3, "98.3"), (0.99995, "99.995")]
)
def test_the_level(confidence: float, text: str):
    assert _level(confidence) == text


def test_the_summary_cannot_contradict_the_tests():
    fields = summarize({}) | {"has_regression": True}
    with pytest.raises(ValueError, match="has_regression"):
        SuiteVerdict.model_validate(
            {
                "tests": {},
                "confidence": 0.95,
                "margin": 0.2,
                "min_valid_runs": 5,
                "k": 5,
                "correction": "none",
                **fields,
            }
        )
