"""Loader behaviour the acceptance tests don't pin down: what the message says."""

from pathlib import Path

import pytest

from agenttrial.suite import SuiteError, load_suite


def message_for(tmp_path: Path, text: str) -> str:
    path = tmp_path / "tests.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SuiteError) as caught:
        load_suite(path)
    assert str(caught.value).startswith(f"{path}: ")
    assert caught.value.__cause__ is not None
    return str(caught.value)


@pytest.mark.parametrize("value", ["2024-13-45", "!!bool maybe", "!!int ''", "!!timestamp no"])
def test_values_that_make_safe_load_raise_non_yaml_errors(tmp_path: Path, value: str):
    assert "invalid YAML" in message_for(tmp_path, f"suite: {value}\n")


def test_syntax_error_gives_the_line(tmp_path: Path):
    assert "line 2" in message_for(tmp_path, "suite: shop\ntests: a: b\n")


def test_every_problem_gets_its_own_clean_line(tmp_path: Path):
    message = message_for(
        tmp_path,
        "suite: shop\n"
        "tests:\n"
        "  - {id: a}\n"
        "  - {id: has space, input: Hi, expect: {tools_in_order: [1]}}\n",
    )
    lines = message.splitlines()[1:]
    assert [line.strip().split(": ")[:2] for line in lines] == [
        ["test 'a'", "a test needs exactly one of input or messages"],
        ["tests entry #2", "id"],
        ["tests entry #2", "expect.tools_in_order[0]"],
    ]
    assert "Value error" not in message
    assert "pydantic.dev" not in message


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("suite: s\ntests: !!set {refund}\n", "tests"),
        ("suite: s\ntests:\n  - {id: a, messages: !!set {hi}}\n", "test 'a': messages"),
        *(
            (
                f"suite: s\ntests:\n  - {{id: a, input: Hi, expect: {{{name}: !!set {{x, y}}}}}}\n",
                f"test 'a': expect.{name}",
            )
            for name in ("tools_in_order", "tools_not_called", "reply_contains")
        ),
    ],
    ids=["tests", "messages", "tools_in_order", "tools_not_called", "reply_contains"],
)
def test_yaml_set_is_not_a_list(tmp_path: Path, text: str, field: str):
    # A set has no order, and order is what several of these fields are about.
    lines = message_for(tmp_path, text).splitlines()[1:]
    assert [line.strip() for line in lines] == [f"{field}: Input should be a valid list"]
