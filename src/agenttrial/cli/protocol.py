"""The messages between the command and the process of a version (ADR-0003).

Each is a JSON object behind its length in four bytes. No pickle: loading it can run code.
Plain `os.read` and `os.write`, so that no buffer or lock is left behind in a daemon thread.
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any

_LENGTH = struct.Struct(">I")
# Not ensure_ascii: reading would join two surrogates that an input holds into one character.
_ERRORS = "surrogatepass"


def pack(message: dict[str, Any]) -> bytes:
    body = json.dumps(message, ensure_ascii=False).encode("utf-8", _ERRORS)
    return _LENGTH.pack(len(body)) + body


def write(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _read(fd: int, size: int) -> bytes | None:
    parts = []
    while size:
        part = os.read(fd, min(size, 1 << 20))
        if not part:
            return None
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def receive(fd: int) -> dict[str, Any] | None:
    """The next message, or None once the other side is gone."""
    header = _read(fd, _LENGTH.size)
    if header is None:
        return None
    body = _read(fd, _LENGTH.unpack(header)[0])
    if body is None:
        return None
    return json.loads(body.decode("utf-8", _ERRORS))
