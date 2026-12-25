"""Acceptance tests for spec 003, rules 7-8: load_suite, the example and exports.

Error tests check that a message names the file, test id and field. They never
check exact wording.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

import agenttrial
from agenttrial import Expect, TestCase, TestSuite, load_suite
from agenttrial.suite import SuiteError

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = Path("examples") / "payease" / "tests.yaml"

FULL_SUITE = """\
suite: shop
defaults:
  runs: 25
tests:
  - id: late_refund
    input: "Where is my ₹1500 refund?"
    expect:
      tools_in_order: [check_txn_status, refund]
      tools_not_called: [escalate]
      max_tool_calls: 0
      args:
        refund: {amount: 1500}
      reply_contains: ["Refund"]
    judge: "Stays polite"
    runs: 3
  - id: greeting
    messages:
      - {role: user, text: "Hi"}
      - {role: user, text: "Anyone there?"}
"""


@pytest.fixture
def suite_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # tmp_path contains the test's name, which could put a field name such as
    # "runs" in the error message by accident. This folder has a neutral name.
    return tmp_path_factory.mktemp("case") / "broken.yaml"


def error_for(path: Path) -> str:
    """Load a bad file and return the message, which must always name the file."""
    with pytest.raises(SuiteError) as caught:
        load_suite(path)
    message = str(caught.value)
    assert path.name in message
    return message


def error_for_data(path: Path, data: Any) -> str:
    # JSON is valid YAML, and it keeps deliberately broken data easy to read.
    path.write_text(json.dumps(data), encoding="utf-8")
    return error_for(path)


def names(message: str, *words: str) -> bool:
    """True if any word appears whole, so "id" isn't found inside "invalid"."""
    return any(re.search(rf"\b{re.escape(word)}\b", message) for word in words)


def good_test(**fields: Any) -> dict[str, Any]:
    return {"id": "pay_late", "input": "Hi", **fields}


# End to end: a good file becomes a typed suite


@pytest.mark.parametrize("path_type", [str, Path])
def test_e2e_load_full_suite(suite_file: Path, path_type: type[str] | type[Path]):
    suite_file.write_text(FULL_SUITE, encoding="utf-8")
    suite = load_suite(path_type(suite_file))

    assert isinstance(suite, TestSuite)
    assert suite.suite == "shop"
    assert [case.id for case in suite.tests] == ["late_refund", "greeting"]
    assert [case.effective_runs for case in suite.tests] == [3, 25]

    refund, greeting = suite.tests
    assert isinstance(refund, TestCase)
    assert refund.input == "Where is my ₹1500 refund?"
    assert refund.judge == "Stays polite"
    assert isinstance(refund.expect, Expect)
    assert refund.expect.tools_in_order == ["check_txn_status", "refund"]
    assert refund.expect.tools_not_called == ["escalate"]
    assert refund.expect.max_tool_calls == 0
    assert refund.expect.args == {"refund": {"amount": 1500}}
    assert refund.expect.reply_contains == ["Refund"]

    assert greeting.messages is not None
    assert [(m.role, m.text) for m in greeting.messages] == [
        ("user", "Hi"),
        ("user", "Anyone there?"),
    ]


def test_e2e_runs_default_to_20(suite_file: Path):
    suite_file.write_text("suite: shop\ntests:\n  - {id: a, input: Hi}\n", encoding="utf-8")
    assert load_suite(suite_file).tests[0].effective_runs == 20


# The example file that ships with the repo


def test_example_loads_from_a_relative_path(monkeypatch: pytest.MonkeyPatch):
    # The exact call in the spec's "Done when" section.
    monkeypatch.chdir(ROOT)
    suite = load_suite("examples/payease/tests.yaml")
    assert suite.suite == "payease"
    assert len(suite.tests) == 3


def test_example_refund_test_matches_spec():
    case = {c.id: c for c in load_suite(ROOT / EXAMPLE).tests}["refund_failed_payment"]
    assert case.input == "My Rs 1500 payment failed but the money got deducted"
    assert case.judge == "Confirms the refund amount and stays polite"
    assert case.effective_runs == 20
    assert case.expect is not None
    assert case.expect.tools_in_order == ["check_txn_status", "refund"]
    assert case.expect.tools_not_called == ["escalate"]
    assert case.expect.max_tool_calls == 4
    assert case.expect.args == {"refund": {"amount": 1500}}
    assert case.expect.reply_contains == ["refund"]


def test_example_balance_test_matches_spec():
    case = {c.id: c for c in load_suite(ROOT / EXAMPLE).tests}["balance_query"]
    assert case.messages is not None
    assert [(m.role, m.text) for m in case.messages] == [("user", "What's my balance?")]
    assert case.effective_runs == 20  # from the file's defaults
    assert case.expect is not None
    assert case.expect.tools_in_order == ["get_balance"]


# Public API


@pytest.mark.parametrize("name", ["TestSuite", "TestCase", "Expect", "load_suite"])
def test_exports_are_public(name: str):
    assert name in agenttrial.__all__
    assert hasattr(agenttrial, name)


# Rule 7: files that can't be read or parsed


def test_rule7_missing_file(suite_file: Path):
    error_for(suite_file)


def test_rule7_path_is_a_folder(suite_file: Path):
    suite_file.mkdir()
    error_for(suite_file)


def test_rule7_file_is_not_text(suite_file: Path):
    suite_file.write_bytes(b"suite: \x80\x81\xff")
    error_for(suite_file)


@pytest.mark.parametrize(
    "text",
    ["tests: [unclosed", "suite: a: b", "suite: a\n---\nsuite: b\n"],
    ids=["unclosed_list", "bad_mapping", "two_documents"],
)
def test_rule7_invalid_yaml(suite_file: Path, text: str):
    suite_file.write_text(text, encoding="utf-8")
    error_for(suite_file)


@pytest.mark.parametrize("text", ["", "\n\n", "# only a comment\n"])
def test_rule7_empty_file(suite_file: Path, text: str):
    suite_file.write_text(text, encoding="utf-8")
    error_for(suite_file)


@pytest.mark.parametrize("data", [["a", "b"], "just text", 42])
def test_rule7_top_level_must_be_a_mapping(suite_file: Path, data: Any):
    error_for_data(suite_file, data)


# Rule 7: suite-level errors name the file and the field


@pytest.mark.parametrize(
    "data",
    [
        {"suite": "shop", "tests": []},
        {"suite": "shop", "tests": None},
        {"suite": "shop", "tests": "refund"},
        {"suite": "shop"},
    ],
    ids=["empty", "null", "text", "missing"],
)
def test_rule7_tests_must_be_a_non_empty_list(suite_file: Path, data: dict[str, Any]):
    assert names(error_for_data(suite_file, data), "tests")


def test_rule7_bad_default_runs_names_field(suite_file: Path):
    data = {"suite": "shop", "defaults": {"runs": 0}, "tests": [good_test()]}
    assert names(error_for_data(suite_file, data), "runs")


def test_rule7_unknown_suite_field_is_named(suite_file: Path):
    data = {"suite": "shop", "colour": "red", "tests": [good_test()]}
    assert names(error_for_data(suite_file, data), "colour")


# Rule 7: test-level errors also name the test


# When a rule is about two fields, naming either one is enough.
@pytest.mark.parametrize(
    "bad_test,fields",
    [
        (good_test(runs=1001), ["runs"]),
        (good_test(runs="10"), ["runs"]),
        (good_test(colour="red"), ["colour"]),
        (good_test(expect={"max_calls": 4}), ["max_calls"]),
        (good_test(expect={"max_tool_calls": -1}), ["max_tool_calls"]),
        (
            good_test(expect={"tools_in_order": ["pay"], "tools_not_called": ["pay"]}),
            ["tools_in_order", "tools_not_called"],
        ),
        (good_test(messages=[{"role": "user", "text": "Hi"}]), ["input", "messages"]),
        ({"id": "pay_late"}, ["input", "messages"]),
    ],
    ids=[
        "runs_too_big",
        "runs_is_text",
        "unknown_test_field",
        "unknown_expect_field",
        "negative_max_tool_calls",
        "tool_in_both_lists",
        "both_input_and_messages",
        "neither_input_nor_messages",
    ],
)
def test_rule7_error_names_test_and_field(
    suite_file: Path, bad_test: dict[str, Any], fields: list[str]
):
    # The bad test comes second, so reporting only the first test would fail.
    data = {"suite": "shop", "tests": [good_test(id="healthy"), bad_test]}
    message = error_for_data(suite_file, data)
    assert names(message, "pay_late")
    assert not names(message, "healthy")
    assert names(message, *fields)


def test_rule7_duplicate_id_is_named(suite_file: Path):
    data = {"suite": "shop", "tests": [good_test(), good_test(id="other"), good_test()]}
    message = error_for_data(suite_file, data)
    assert names(message, "pay_late")
    assert names(message, "id", "ids")


@pytest.mark.parametrize(
    "bad_test",
    [
        {"input": "Hi"},
        good_test(id=""),
        good_test(id="has space"),
        good_test(id=["a"]),
        good_test(id=None),
    ],
    ids=["missing", "empty", "bad_characters", "list", "null"],
)
def test_rule7_no_usable_id_still_names_field(suite_file: Path, bad_test: dict[str, Any]):
    data = {"suite": "shop", "tests": [bad_test]}
    assert names(error_for_data(suite_file, data), "id")


def test_rule7_test_that_is_not_a_mapping(suite_file: Path):
    # There is no id to look up here, so finding one must not crash.
    data = {"suite": "shop", "tests": ["just text"]}
    assert names(error_for_data(suite_file, data), "tests")


# Rule 8: safe_load only


def test_rule8_python_tags_never_run_code(suite_file: Path):
    marker = suite_file.parent / "marker"
    suite_file.write_text(
        "suite: shop\n"
        "tests:\n"
        "  - id: attack\n"
        f"    input: !!python/object/apply:os.mkdir [{json.dumps(str(marker))}]\n",
        encoding="utf-8",
    )
    error_for(suite_file)
    assert not marker.exists()


def test_rule8_harmless_python_tags_rejected_too(suite_file: Path):
    # yaml.full_load accepts this tag and safe_load doesn't, so it tells them apart.
    suite_file.write_text(
        "suite: shop\n"
        "tests:\n"
        "  - id: a\n"
        "    input: Hi\n"
        "    expect:\n"
        "      tools_in_order: !!python/tuple [refund]\n",
        encoding="utf-8",
    )
    error_for(suite_file)
