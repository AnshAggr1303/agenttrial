from typing import Any

import pytest
from pydantic import ValidationError

from agenttrial.suite import TestCase, TestSuite


def test_shared_test_case_keeps_each_suites_default():
    case = TestCase(id="a", input="Hi")
    first = TestSuite.model_validate({"suite": "first", "defaults": {"runs": 30}, "tests": [case]})
    second = TestSuite(suite="second", tests=[case])

    assert first.tests[0].effective_runs == 30
    assert second.tests[0].effective_runs == 10
    assert case.effective_runs == 10
    assert first.tests[0].runs is None  # the default is not written into the user's field


def test_empty_input_allowed():
    assert TestCase(id="a", input="").input == ""


@pytest.mark.parametrize(
    "data",
    [
        {"id": "a", "messages": []},
        {"id": "a", "messages": [{"role": "bot", "text": "Hi"}]},
        {"id": "a", "messages": [{"role": "user"}]},
        {"id": 7, "input": "Hi"},
    ],
    ids=["no_messages", "unknown_role", "no_text", "numeric_id"],
)
def test_bad_test_case_rejected(data: dict[str, Any]):
    with pytest.raises(ValidationError):
        TestCase.model_validate(data)
