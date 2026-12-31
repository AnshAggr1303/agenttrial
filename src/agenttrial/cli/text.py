"""Making text safe to show: no API keys, no control characters, no endless values."""

from __future__ import annotations

import os
import re
from typing import Any

from agenttrial.adapters.recorder import clean_text

_SECRET_NAME = re.compile(r"API_?KEY|(_KEY|_TOKEN|_SECRET|PASSWORD)$", re.IGNORECASE)
# A shorter value is no key, and replacing it would garble ordinary words.
_MIN_SECRET = 6
_BREAKS = re.compile(r"[\s\x00-\x1f\x7f-\x9f]+")


class CliError(Exception):
    """The user has to fix something. The message is meant for them."""


def redact(text: str) -> str:
    """Replace the values of environment variables that look like keys."""
    secrets: set[str] = set()
    for name, value in os.environ.items():
        if _SECRET_NAME.search(name):
            # Also each piece: a key with a line break may show up escaped or split.
            secrets.update((value.strip(), *_BREAKS.split(value)))
    # The longest first, so that a whole key goes before its pieces.
    for secret in sorted(secrets, key=len, reverse=True):
        if len(secret) >= _MIN_SECRET:
            text = text.replace(secret, "[redacted]")
    return text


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
    """`redact` on every string of plain data, keys too."""
    if isinstance(data, str):
        return redact(clean_text(data))
    if isinstance(data, dict):
        return {redact_data(key): redact_data(value) for key, value in data.items()}
    if isinstance(data, list):
        return [redact_data(item) for item in data]
    return data
