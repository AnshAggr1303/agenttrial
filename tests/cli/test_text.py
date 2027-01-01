import json

import pytest

from agenttrial.cli.text import clean, forgetting_keys, redact, redact_data, remember_keys


@pytest.mark.parametrize("name", ["OPENAI_APIKEY", "GH_TOKEN", "DB_PASSWORD", "aws_secret_key"])
def test_other_names_of_keys(name: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(name, "value-123456")
    assert redact("got value-123456!") == "got [redacted]!"


def test_ordinary_variables_and_short_values_stay(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false-value")
    monkeypatch.setenv("DUMMY_API_KEY", "x")
    assert redact("x false-value") == "x false-value"


def test_clean_escapes_before_it_cuts():
    assert clean("a\nb\x1bc") == "a\\nb\\x1bc"
    assert clean("abcdef", 4) == "abc\u2026"
    assert clean("abcdef", None) == "abcdef"


def test_clean_redacts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SOME_API_KEY", "value-123456")
    assert clean("got value-123456") == "got [redacted]"


def test_remembered_keys_stay_hidden_until_the_command_ends(monkeypatch: pytest.MonkeyPatch):
    with forgetting_keys():
        monkeypatch.setenv("SOME_API_KEY", "value-123456")
        remember_keys()
        monkeypatch.delenv("SOME_API_KEY")
        assert redact("got value-123456") == "got [redacted]"
    # A process that runs many commands must not collect their keys.
    assert redact("got value-123456") == "got value-123456"


@pytest.mark.parametrize(
    "key", ['ab"cd\\ef12', "it's\"q9\\x", "p\u00e4ssw\u00f6rd", "two\nlines-of-key"]
)
def test_escaped_forms_of_a_key_are_replaced(key: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SOME_API_KEY", key)
    written = (json.dumps(key), json.dumps(key, ensure_ascii=False), repr(key))
    for form in (key, *(text[1:-1] for text in written)):
        assert redact(f"<{form}>") == "<[redacted]>"


def test_a_short_key_stays_even_if_its_escaped_form_is_long(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SOME_API_KEY", "\u00e4\u00e4")
    assert redact(json.dumps("\u00e4\u00e4")) == json.dumps("\u00e4\u00e4")


def test_the_longest_form_of_any_key_goes_first(monkeypatch: pytest.MonkeyPatch):
    # The second key is the start of the first one's JSON form, which is longer than both.
    monkeypatch.setenv("ONE_API_KEY", 'abc"defgh')
    monkeypatch.setenv("TWO_API_KEY", 'abc\\"d')
    assert redact('abc\\"defgh') == "[redacted]"


@pytest.mark.parametrize(
    ("key", "number", "hidden"),
    [
        ("123456", 123456, True),
        ("123456", 123456.0, True),
        ("123456", -123456, False),
        ("123456", 1234567, False),
        ("123456", 123456.5, False),
        ("0123456", 123456, True),
        ("012345", 12345, False),
        ("000500", 500, False),
        ("000000", 0, False),
        ("000001", True, False),
        ("12_3456", 123456, False),
        (str(2**53 + 1), float(2**53), False),
        ("9" * 5000, float("inf"), False),
        ("\u00b2" * 8, 22222222, False),
    ],
)
def test_numbers_that_are_a_key(
    key: str, number: float, hidden: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SOME_TOKEN", key)
    [found] = redact_data([number])
    assert found == "[redacted]" if hidden else found is number
