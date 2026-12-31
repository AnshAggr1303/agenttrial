import pytest

from agenttrial.cli.text import clean, forgetting_keys, redact, remember_keys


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
