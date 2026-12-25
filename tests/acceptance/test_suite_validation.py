"""Acceptance tests for spec 003, rules 9-12 and the SuiteError export.

Error tests check that a message names the key, line, test id or field. They never
check exact wording.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import agenttrial
from agenttrial import Expect, load_suite
from agenttrial.suite import SuiteError

# Marks the line holding the repeated key. It is removed before the file is written.
REPEAT = "@@"

# Pushes the YAML far down the file, so its line numbers can't be mistaken for a
# column, a count or a position in the tests list.
PADDING = "# padding\n" * 200


@pytest.fixture
def suite_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # tmp_path contains the test's name; this folder has a neutral one.
    return tmp_path_factory.mktemp("case") / "broken.yaml"


def error_for(path: Path, text: str) -> str:
    """Load a bad file and return the message without the path.

    The path is dropped because it holds numbers that could pass for a line number.
    """
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SuiteError) as caught:
        load_suite(path)
    message = str(caught.value)
    assert path.name in message
    return message.replace(str(path), "")


def error_for_tests(path: Path, *tests: Any, **suite_fields: Any) -> str:
    # JSON is valid YAML, and it keeps deliberately broken data easy to read.
    return error_for(path, json.dumps({"suite": "shop", **suite_fields, "tests": tests}))


def error_for_repeat(path: Path, text: str, key: str) -> str:
    """Load a file with one repeated key; the message must name the key and its line."""
    text = PADDING + text
    line = text[: text.index(REPEAT)].count("\n") + 1
    message = error_for(path, text.replace(REPEAT, ""))
    assert names(message, key)
    assert names(message, str(line))
    return message


def count(message: str, word: str) -> int:
    """How often a word appears whole, so "id" isn't found inside "invalid"."""
    return len(re.findall(rf"\b{re.escape(word)}\b", message))


def names(message: str, *words: str) -> bool:
    return any(count(message, word) for word in words)


def good_test(**fields: Any) -> dict[str, Any]:
    return {"id": "pay_late", "input": "Hi", **fields}


# Public API


def test_suite_error_is_public():
    assert "SuiteError" in agenttrial.__all__
    assert getattr(agenttrial, "SuiteError", None) is SuiteError


# Rule 9: a key repeated in one mapping is an error


@pytest.mark.parametrize(
    "text,key",
    [
        (
            "suite: shop\n"
            "tests:\n"
            "  - {id: first, input: Hi}\n"
            "tests:@@\n"
            "  - {id: second, input: Hi}\n",
            "tests",
        ),
        (
            "suite: shop\ndefaults:\n  runs: 5\n  runs: 6@@\ntests:\n  - {id: first, input: Hi}\n",
            "runs",
        ),
    ],
    ids=["two_tests_blocks", "defaults"],
)
def test_rule9_repeat_outside_tests(suite_file: Path, text: str, key: str):
    error_for_repeat(suite_file, text, key)


@pytest.mark.parametrize(
    "body,key",
    [
        ("    judge: Polite\n    judge: Short@@\n", "judge"),
        ("    judge: Polite\n    judge: Polite@@\n", "judge"),
        ("    expect:\n      max_tool_calls: 1\n      max_tool_calls: 2@@\n", "max_tool_calls"),
        (
            "    expect:\n"
            "      args:\n"
            "        refund: {amount: 1}\n"
            "        lookup: {amount: 1}\n"
            "        refund: {amount: 2}@@\n",
            "refund",
        ),
        (
            "    expect:\n"
            "      args:\n"
            "        refund:\n"
            "          extra:\n"
            "            currency: INR\n"
            "            currency: USD@@\n",
            "currency",
        ),
        (
            "    expect:\n"
            "      args:\n"
            "        refund:\n"
            "          items:\n"
            "            - sku: 1\n"
            "              sku: 2@@\n",
            "sku",
        ),
        ("    expect: {max_tool_calls: 1, max_tool_calls: 2}@@\n", "max_tool_calls"),
        ('    "runs": 5\n    runs: 6@@\n', "runs"),
        ("    runs: 5\n    'runs': 6@@\n", "runs"),
    ],
    ids=[
        "test",
        "same_value",
        "expect",
        "args",
        "nested_arg_value",
        "mapping_in_arg_list",
        "flow_style",
        "quoted_first",
        "quoted_second",
    ],
)
def test_rule9_repeat_inside_a_test(suite_file: Path, body: str, key: str):
    text = (
        "suite: shop\n"
        "tests:\n"
        "  - {id: healthy, input: Hi}\n"
        "  - id: pay_late\n"
        "    input: Hi\n"
        f"{body}"
    )
    message = error_for_repeat(suite_file, text, key)
    assert names(message, "pay_late")
    assert not names(message, "healthy")


def test_rule9_repeat_inside_a_message(suite_file: Path):
    text = (
        "suite: shop\n"
        "tests:\n"
        "  - id: pay_late\n"
        "    messages:\n"
        "      - role: user\n"
        "        text: Hi\n"
        "        text: Hello@@\n"
    )
    assert names(error_for_repeat(suite_file, text, "text"), "pay_late")


def test_rule9_test_is_named_when_its_id_comes_after_the_repeat(suite_file: Path):
    text = "suite: shop\ntests:\n  - input: Hi\n    runs: 5\n    runs: 6@@\n    id: pay_late\n"
    assert names(error_for_repeat(suite_file, text, "runs"), "pay_late")


def test_rule9_repeated_id_key(suite_file: Path):
    # Which of the two ids names the test is left open by the spec.
    text = "suite: shop\ntests:\n  - id: one\n    id: two@@\n    input: Hi\n"
    error_for_repeat(suite_file, text, "id")


def test_rule9_repeat_next_to_a_merge_is_still_an_error(suite_file: Path):
    text = (
        "suite: shop\n"
        "tests:\n"
        "  - id: healthy\n"
        "    input: Hi\n"
        "    expect: &base {max_tool_calls: 1}\n"
        "  - id: pay_late\n"
        "    input: Hi\n"
        "    expect:\n"
        "      <<: *base\n"
        "      max_tool_calls: 2\n"
        "      max_tool_calls: 3@@\n"
    )
    assert names(error_for_repeat(suite_file, text, "max_tool_calls"), "pay_late")


@pytest.mark.parametrize(
    "text",
    [
        "suite: shop\n"
        "tests:\n"
        "  - id: a\n"
        "    input: Hi\n"
        "    expect: {args: {refund: &loop {again: *loop}}}\n",
        "suite: shop\ntests: &loop\n  - *loop\n",
        "suite: shop\ntests:\n  - &loop\n    id: a\n    input: Hi\n    <<: *loop\n",
    ],
    ids=["mapping_in_args", "tests_list", "merge"],
)
def test_rule9_recursive_alias(suite_file: Path, text: str):
    error_for(suite_file, text)


# Rule 9: files that look similar but repeat nothing must still load


def test_rule9_same_key_in_different_mappings_loads(suite_file: Path):
    suite_file.write_text(
        "suite: shop\n"
        "defaults: {runs: 5}\n"
        "tests:\n"
        "  - id: a\n"
        "    input: Hi\n"
        "    runs: 6\n"
        "    expect:\n"
        "      args:\n"
        "        refund: {amount: 1, fee: {amount: 2}}\n"
        "        charge: {amount: 3}\n"
        "  - {id: b, input: Hi, runs: 7}\n",
        encoding="utf-8",
    )
    suite = load_suite(suite_file)
    assert [case.effective_runs for case in suite.tests] == [6, 7]
    assert suite.tests[0].expect is not None
    assert suite.tests[0].expect.args == {
        "refund": {"amount": 1, "fee": {"amount": 2}},
        "charge": {"amount": 3},
    }


@pytest.mark.parametrize(
    "expect",
    [
        "{<<: *base, max_tool_calls: 2}",
        "{max_tool_calls: 2, <<: *base}",
        "{<<: [*base, *other], max_tool_calls: 2}",
    ],
    ids=["merge_first", "merge_last", "two_merges_sharing_a_key"],
)
def test_rule9_overriding_a_merged_key_loads(suite_file: Path, expect: str):
    suite_file.write_text(
        "suite: shop\n"
        "tests:\n"
        "  - {id: a, input: Hi, expect: &base {max_tool_calls: 1, reply_contains: [ok]}}\n"
        "  - {id: b, input: Hi, expect: &other {max_tool_calls: 9}}\n"
        f"  - {{id: c, input: Hi, expect: &merged {expect}}}\n"
        # Merging an already merged mapping, and overriding the same key again.
        "  - {id: d, input: Hi, expect: {<<: *merged, max_tool_calls: 3}}\n",
        encoding="utf-8",
    )
    expects = [case.expect for case in load_suite(suite_file).tests]
    assert [e.max_tool_calls for e in expects if e] == [1, 9, 2, 3]
    assert [e.reply_contains for e in expects if e] == [["ok"], [], ["ok"], ["ok"]]


def test_rule9_alias_reused_between_tests_loads(suite_file: Path):
    suite_file.write_text(
        "suite: shop\n"
        "tests:\n"
        "  - {id: a, input: Hi, expect: &shared {args: {refund: {amount: 1}}}}\n"
        "  - {id: b, input: Hi, expect: *shared}\n"
        "  - {id: c, input: Hi, expect: *shared}\n",
        encoding="utf-8",
    )
    expects = [case.expect for case in load_suite(suite_file).tests]
    assert [e.args for e in expects if e] == [{"refund": {"amount": 1}}] * 3


# Rule 10: duplicate ids are reported together with other errors


def test_rule10_other_error_in_a_different_test(suite_file: Path):
    message = error_for_tests(
        suite_file, good_test(), good_test(id="other", runs=0), good_test(), good_test()
    )
    # Three copies, still reported once.
    assert count(message, "pay_late") == 1
    assert names(message, "id", "ids")
    assert names(message, "other")
    assert names(message, "runs")


@pytest.mark.parametrize("broken", [0, 1], ids=["first_copy", "second_copy"])
def test_rule10_other_error_in_a_duplicated_test(suite_file: Path, broken: int):
    tests = [good_test(), good_test()]
    tests[broken]["runs"] = 0
    message = error_for_tests(suite_file, *tests)
    assert names(message, "pay_late")
    # The runs error names the test too, so only the id field proves the duplicate.
    assert names(message, "id", "ids")
    assert names(message, "runs")


def test_rule10_other_error_outside_tests(suite_file: Path):
    message = error_for_tests(suite_file, good_test(), good_test(), defaults={"runs": 0})
    assert count(message, "pay_late") == 1
    assert names(message, "runs")


def test_rule10_every_duplicated_id_is_reported_once(suite_file: Path):
    message = error_for_tests(
        suite_file,
        good_test(id="alpha"),
        good_test(id="beta"),
        good_test(id="alpha"),
        good_test(id="beta"),
        good_test(id="other", runs=0),
    )
    assert count(message, "alpha") == 1
    assert count(message, "beta") == 1
    assert names(message, "runs")


def test_rule10_unusable_entries_do_not_hide_a_duplicate(suite_file: Path):
    # A list can't be hashed, and text or null has no id to look up.
    message = error_for_tests(
        suite_file,
        good_test(id=["x"]),
        good_test(id=["x"]),
        {"input": "Hi"},
        "just text",
        None,
        good_test(),
        good_test(),
    )
    assert count(message, "pay_late") == 1


def test_rule10_no_duplicates_none_reported(suite_file: Path):
    message = error_for_tests(suite_file, good_test(), good_test(id="other", runs=0))
    assert names(message, "runs")
    assert not names(message, "pay_late")
    assert not names(message, "id", "ids")


# Rule 11: tool names are not empty

EMPTY_TOOL_NAMES = pytest.mark.parametrize(
    "field,value",
    [
        ("tools_in_order", [""]),
        ("tools_in_order", ["refund", ""]),
        ("tools_not_called", [""]),
        ("tools_not_called", ["refund", ""]),
        ("args", {"": {"amount": 1}}),
        ("args", {"refund": {"amount": 1}, "": {}}),
    ],
    ids=[
        "in_order_only",
        "in_order_second",
        "not_called_only",
        "not_called_second",
        "args_only",
        "args_second",
    ],
)


@EMPTY_TOOL_NAMES
def test_rule11_model_rejects_empty_tool_name(field: str, value: Any):
    with pytest.raises(ValidationError):
        Expect.model_validate({field: value})


@EMPTY_TOOL_NAMES
def test_rule11_load_suite_names_test_and_field(suite_file: Path, field: str, value: Any):
    message = error_for_tests(suite_file, good_test(id="healthy"), good_test(expect={field: value}))
    assert names(message, "pay_late")
    assert not names(message, "healthy")
    assert names(message, field)


# Rule 12: paths the OS can't accept


@pytest.mark.parametrize("path_type", [str, Path])
@pytest.mark.parametrize(
    "bad",
    # Python can turn \udcff into a raw byte for the OS but not \ud800, so the two
    # fail in different places.
    ["\0", "\ud800", "\udcff"],
    ids=["null_byte", "lone_surrogate", "escaped_byte_surrogate"],
)
def test_rule12_impossible_path(bad: str, path_type: type[str] | type[Path]):
    with pytest.raises(SuiteError) as caught:
        load_suite(path_type(f"odd_name{bad}.yaml"))
    message = str(caught.value)
    # How the bad character is shown is open; the rest of the name must be there.
    assert "odd_name" in message
    message.encode("utf-8")  # or printing the error would itself crash
