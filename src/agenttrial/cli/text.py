"""Making text safe to show: no API keys, no control characters, no endless values."""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from typing import Any

from agenttrial.adapters.recorder import clean_text
from agenttrial.format import Conversation

_SECRET_NAME = re.compile(r"API_?KEY|(_KEY|_TOKEN|_SECRET|PASSWORD)$", re.IGNORECASE)
# A shorter value is no key, and replacing it would garble ordinary words.
_MIN_SECRET = 6
_BREAKS = re.compile(r"[\s\x00-\x1f\x7f-\x9f]+")
_DIGITS = re.compile(r"[0-9]+")
# Keys that may be gone from the environment again when we print. Only ever in memory.
_remembered: set[str] = set()


class CliError(Exception):
    """The user has to fix something. The message is meant for them."""


def _keys() -> set[str]:
    """What must not be shown of the keys that are in the environment now."""
    secrets: set[str] = set()
    for name, value in os.environ.items():
        if _SECRET_NAME.search(name):
            # Also each piece: a key with a line break may show up escaped or split.
            secrets.update((value.strip(), *_BREAKS.split(value)))
    return secrets


def remember_keys() -> None:
    """Keep hiding today's keys, also once the environment has changed."""
    _remembered.update(_keys())


def known_keys() -> list[str]:
    """For the command: what a version's process knows must be hidden, now or before."""
    remember_keys()
    return [key for key in _remembered if len(key) >= _MIN_SECRET]


def learn_keys(keys: Iterable[str]) -> None:
    """Hide the keys that a version's process knows. Only ever in memory."""
    _remembered.update(keys)


@contextlib.contextmanager
def forgetting_keys() -> Iterator[None]:
    """For one command: the next one in this process starts without its keys."""
    try:
        yield
    finally:
        _remembered.clear()


def _secrets() -> list[str]:
    """The keys to hide, now or remembered."""
    return [key for key in _keys() | _remembered if len(key) >= _MIN_SECRET]


def _forms(key: str) -> set[str]:
    """The key as it is, and as JSON and Python's repr write it inside a string."""
    written = (json.dumps(key), json.dumps(key, ensure_ascii=False), repr(key))
    return {key, *(text[1:-1] for text in written)}


def redact(text: str) -> str:
    """Replace the values of environment variables that look like keys."""
    # The longest first, of all keys, so that a whole form goes before its pieces.
    forms = {form for key in _secrets() for form in _forms(key)}
    for form in sorted(forms, key=len, reverse=True):
        text = text.replace(form, "[redacted]")
    return text


def _is_key(number: float) -> bool:
    """Whether the whole of a number is a key that is all digits."""
    for key in _secrets():
        if _DIGITS.fullmatch(key):
            with contextlib.suppress(ValueError):  # more digits than int() takes
                value = int(key)  # not float(key), which rounds long ones
                # By the number's digits: or the key 000500 would hide every 500.
                if value >= 10 ** (_MIN_SECRET - 1) and number == value:
                    return True
    return False


def clean(text: str, limit: int | None = 100) -> str:
    """One safe line of text that isn't ours."""
    # In this order: a key that was cut or escaped first would no longer be found.
    text = redact(text)
    text = "".join(
        char if char.isprintable() else char.encode("unicode_escape", "backslashreplace").decode()
        for char in text
    )
    if limit is not None and len(text) > limit:
        text = text[: limit - 1] + "\u2026"
    return text


def redact_data(data: Any) -> Any:
    """`redact` on every string of plain data, keys too, and on numbers that are a key."""
    if isinstance(data, str):
        return redact(clean_text(data))
    if isinstance(data, dict):
        return {redact_data(key): redact_data(value) for key, value in data.items()}
    if isinstance(data, list):
        return [redact_data(item) for item in data]
    if isinstance(data, int | float) and _is_key(data):
        return "[redacted]"
    return data


def redact_conversation(conversation: Conversation) -> Conversation:
    """A copy for the disk: without keys in anything that the agent wrote.

    The version, test id and run number stay, as they say where the run is saved.
    """
    data = conversation.model_dump()
    for turn in data["turns"]:
        turn["text"] = redact_data(turn["text"])
        for call in turn["tool_calls"]:
            # Field by field: a key may be a word like "result", which names a field.
            for name in ("name", "args", "result", "error"):
                call[name] = redact_data(call[name])
    data["outcome"]["error"] = redact_data(data["outcome"]["error"])
    return Conversation.model_validate(data)
