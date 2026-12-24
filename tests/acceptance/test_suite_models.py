"""Acceptance tests for spec 003, rules 1-6: the test suite models.

Names start with the rule they cover. Bad data goes through model_validate, so
the type checker doesn't flag the mistakes we make on purpose.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from agenttrial.suite import Expect, TestCase, TestSuite

# Not real integers from 1 to 1000. True matters because bool is an int in Python.
BAD_RUNS = [0, -1, 1001, 10**12, "10", "many", 1.5, True, [10]]


def case_data(**fields: Any) -> dict[str, Any]:
    return {"id": "refund", "input": "Refund me", **fields}


def suite_data(*tests: Any, **fields: Any) -> dict[str, Any]:
    return {"suite": "payease", "tests": list(tests), **fields}


# Rule 1: exactly one of `input` or `messages`


def test_rule1_input_only():
    case = TestCase.model_validate({"id": "refund", "input": "Refund me"})
    assert case.id == "refund"
    assert case.input == "Refund me"


def test_rule1_messages_only_keeps_order():
    case = TestCase.model_validate(
        {
            "id": "balance",
            "messages": [
                {"role": "user", "text": "Hi"},
                {"role": "user", "text": "What's my balance?"},
            ],
        }
    )
    assert case.messages is not None
    assert [(m.role, m.text) for m in case.messages] == [
        ("user", "Hi"),
        ("user", "What's my balance?"),
    ]


def test_rule1_both_input_and_messages_rejected():
    with pytest.raises(ValidationError):
        TestCase.model_validate(case_data(messages=[{"role": "user", "text": "Hi"}]))


def test_rule1_neither_input_nor_messages_rejected():
    with pytest.raises(ValidationError):
        TestCase.model_validate({"id": "refund"})


@pytest.mark.parametrize("value", [5, ["Refund me"], {"text": "Refund me"}])
def test_rule1_input_must_be_a_string(value: Any):
    with pytest.raises(ValidationError):
        TestCase.model_validate({"id": "refund", "input": value})


@pytest.mark.parametrize("value", ["Hi", {"role": "user", "text": "Hi"}, ["Hi"]])
def test_rule1_messages_must_be_a_list_of_objects(value: Any):
    with pytest.raises(ValidationError):
        TestCase.model_validate({"id": "refund", "messages": value})


# Rule 2: ids are unique, non-empty, and only letters, digits, `_` and `-`


@pytest.mark.parametrize("good_id", ["a", "7", "refund_failed_payment", "Refund-2_b"])
def test_rule2_valid_ids(good_id: str):
    assert TestCase.model_validate(case_data(id=good_id)).id == good_id


# "refund\n" catches a regex that ends in `$`, which allows a trailing newline.
@pytest.mark.parametrize(
    "bad_id", ["", " ", "has space", "a.b", "a/b", "a:b", "refund!", "refund\n", None, ["a"]]
)
def test_rule2_invalid_ids_rejected(bad_id: Any):
    with pytest.raises(ValidationError):
        TestCase.model_validate(case_data(id=bad_id))


def test_rule2_id_is_required():
    with pytest.raises(ValidationError):
        TestCase.model_validate({"input": "Refund me"})


def test_rule2_duplicate_ids_rejected():
    # The duplicates aren't neighbours, so comparing adjacent ids isn't enough.
    tests = [case_data(id="a"), case_data(id="b"), case_data(id="a")]
    with pytest.raises(ValidationError):
        TestSuite.model_validate(suite_data(*tests))


def test_rule2_many_unique_ids_keep_order():
    ids = [f"test-{n}" for n in range(1000)]
    suite = TestSuite.model_validate(suite_data(*(case_data(id=i) for i in ids)))
    assert suite.suite == "payease"
    assert [case.id for case in suite.tests] == ids


# Rule 3: `runs` is an integer from 1 to 1000


@pytest.mark.parametrize("runs", [1, 1000])
def test_rule3_boundary_runs_allowed(runs: int):
    assert TestCase.model_validate(case_data(runs=runs)).effective_runs == runs


@pytest.mark.parametrize("runs", [1, 1000])
def test_rule3_boundary_default_runs_allowed(runs: int):
    suite = TestSuite.model_validate(suite_data(case_data(), defaults={"runs": runs}))
    assert suite.tests[0].effective_runs == runs


@pytest.mark.parametrize("runs", BAD_RUNS)
def test_rule3_bad_runs_rejected(runs: Any):
    with pytest.raises(ValidationError):
        TestCase.model_validate(case_data(runs=runs))


@pytest.mark.parametrize("runs", BAD_RUNS)
def test_rule3_bad_default_runs_rejected(runs: Any):
    # The test sets its own runs, so the unused default must still be checked.
    with pytest.raises(ValidationError):
        TestSuite.model_validate(suite_data(case_data(runs=5), defaults={"runs": runs}))


# Rule 4: `expect` and every field inside it are optional; max_tool_calls >= 0


def test_rule4_expect_and_judge_are_optional():
    assert TestCase.model_validate(case_data()).id == "refund"


def test_rule4_empty_expect_allowed():
    Expect.model_validate({})
    TestCase.model_validate(case_data(expect={}))


@pytest.mark.parametrize(
    "field,value",
    [
        ("tools_in_order", ["check_txn_status", "refund"]),
        ("tools_not_called", ["escalate"]),
        ("max_tool_calls", 4),
        ("args", {"refund": {"amount": 1500, "meta": {"tags": ["late"]}}}),
        ("reply_contains", ["refund", "1500"]),
    ],
)
def test_rule4_each_expect_field_works_alone(field: str, value: Any):
    assert getattr(Expect.model_validate({field: value}), field) == value


def test_rule4_test_keeps_expect_and_judge():
    case = TestCase.model_validate(case_data(expect={"max_tool_calls": 4}, judge="Stays polite"))
    assert case.expect is not None
    assert case.expect.max_tool_calls == 4
    assert case.judge == "Stays polite"


def test_rule4_zero_max_tool_calls_allowed():
    # Zero means "must not call tools", so it can't be confused with "not set".
    assert Expect.model_validate({"max_tool_calls": 0}).max_tool_calls == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_tool_calls", -1),
        ("max_tool_calls", "many"),
        ("tools_in_order", "refund"),
        ("tools_not_called", "escalate"),
        ("args", {"refund": 1500}),
        ("args", ["refund"]),
        ("reply_contains", "refund"),
    ],
)
def test_rule4_bad_expect_values_rejected(field: str, value: Any):
    with pytest.raises(ValidationError):
        Expect.model_validate({field: value})


# Rule 5: a tool can't be both expected and forbidden


def test_rule5_tool_in_both_lists_rejected():
    with pytest.raises(ValidationError):
        Expect.model_validate(
            {
                "tools_in_order": ["check_txn_status", "refund"],
                "tools_not_called": ["escalate", "refund"],
            }
        )


def test_rule5_different_tools_allowed():
    expect = Expect.model_validate({"tools_in_order": ["refund"], "tools_not_called": ["escalate"]})
    assert expect.tools_in_order == ["refund"]
    assert expect.tools_not_called == ["escalate"]


# Rules 3 and 6: effective_runs is the test's runs, then defaults.runs, then 10


@pytest.mark.parametrize(
    "test_runs,default_runs,expected",
    [
        (20, 30, 20),
        (1, 1000, 1),
        (20, None, 20),
        (None, 30, 30),
        (None, None, 10),
    ],
)
def test_rule6_effective_runs_in_a_suite(
    test_runs: int | None, default_runs: int | None, expected: int
):
    # None means "leave the field out", as a user would in the file.
    case = case_data() if test_runs is None else case_data(runs=test_runs)
    extra = {} if default_runs is None else {"defaults": {"runs": default_runs}}
    suite = TestSuite.model_validate(suite_data(case, **extra))
    assert suite.tests[0].effective_runs == expected


def test_rule6_empty_defaults_fall_back_to_10():
    suite = TestSuite.model_validate(suite_data(case_data(), defaults={}))
    assert suite.tests[0].effective_runs == 10


def test_rule6_each_test_resolves_its_own_runs():
    suite = TestSuite.model_validate(
        suite_data(case_data(id="own", runs=5), case_data(id="inherits"), defaults={"runs": 30})
    )
    assert [case.effective_runs for case in suite.tests] == [5, 30]


def test_rule6_prebuilt_test_cases_use_suite_defaults():
    # Suites can be built in Python too, not only from raw dicts.
    case = TestCase.model_validate(case_data())
    suite = TestSuite.model_validate(suite_data(case, defaults={"runs": 30}))
    assert suite.tests[0].effective_runs == 30


def test_rule6_standalone_test_case():
    assert TestCase.model_validate(case_data(runs=20)).effective_runs == 20
    assert TestCase.model_validate(case_data()).effective_runs == 10


# Strict style ("What to build"): unknown fields are rejected at every level


@pytest.mark.parametrize(
    "data",
    [
        suite_data(case_data(), extra=1),
        suite_data(case_data(), defaults={"runs": 10, "extra": 1}),
        suite_data(case_data(extra=1)),
        suite_data(case_data(expect={"extra": 1})),
        suite_data({"id": "a", "messages": [{"role": "user", "text": "Hi", "extra": 1}]}),
    ],
    ids=["suite", "defaults", "test", "expect", "message"],
)
def test_strict_unknown_fields_rejected(data: dict[str, Any]):
    with pytest.raises(ValidationError):
        TestSuite.model_validate(data)
