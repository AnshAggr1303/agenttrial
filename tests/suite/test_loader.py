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


def test_every_repeated_key_is_listed(tmp_path: Path):
    # No __cause__ here, so message_for doesn't fit: no exception led to this error.
    path = tmp_path / "tests.yaml"
    path.write_text(
        "suite: a\n"
        "suite: b\n"
        "tests:\n"
        "  - {id: one, input: Hi, input: Yo}\n"
        "  - {input: Hi, runs: 1, runs: 2}\n",
        encoding="utf-8",
    )
    with pytest.raises(SuiteError) as caught:
        load_suite(path)
    assert [line.strip() for line in str(caught.value).splitlines()[1:]] == [
        "line 2: repeated key 'suite'",
        "test 'one': line 4: repeated key 'input'",
        "tests entry #2: line 5: repeated key 'runs'",
    ]


def test_duplicate_id_alone_is_reported_once(tmp_path: Path):
    message = message_for(
        tmp_path, "suite: s\ntests:\n  - {id: a, input: Hi}\n  - {id: a, input: Yo}\n"
    )
    assert message.splitlines()[1:] == ["  duplicate test id: a"]


def test_nested_aliases_are_walked_once(tmp_path: Path):
    # 2**40 paths lead to the first list, so a walk that follows each would never end.
    levels = "".join(f"        x{n}: &x{n} [*x{n - 1}, *x{n - 1}]\n" for n in range(1, 41))
    path = tmp_path / "tests.yaml"
    path.write_text(
        "suite: s\ntests:\n  - id: a\n    input: Hi\n    expect:\n      args:\n"
        f"       refund:\n        x0: &x0 [1]\n{levels}",
        encoding="utf-8",
    )
    assert [case.id for case in load_suite(path).tests] == ["a"]


def test_non_ascii_path_is_shown_as_written(tmp_path: Path):
    path = tmp_path / "pruebas ñ 测试.yaml"
    with pytest.raises(SuiteError) as caught:
        load_suite(path)
    assert str(caught.value).startswith(f"{path}: cannot read file")
