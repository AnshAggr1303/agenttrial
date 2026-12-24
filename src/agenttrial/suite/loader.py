"""Read a tests.yaml file into a TestSuite, or explain what is wrong with it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from pydantic_core import ErrorDetails

from agenttrial.suite.models import TestSuite


class SuiteError(Exception):
    """A tests.yaml file that can't be loaded. The message is meant for the user."""


def load_suite(path: str | Path) -> TestSuite:
    """Load and validate a test suite file. Every failure raises SuiteError."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteError(f"{path}: cannot read file: {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise SuiteError(f"{path}: not valid UTF-8 at byte {exc.start}") from exc

    try:
        data = yaml.safe_load(text)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark or exc.context_mark
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        what = ", ".join(part for part in (exc.context, exc.problem) if part)
        raise SuiteError(f"{path}: invalid YAML{where}: {what}") from exc
    except Exception as exc:
        # safe_load also leaks plain ValueError, KeyError and others for bad values.
        reason = " ".join(str(exc).split())
        raise SuiteError(f"{path}: invalid YAML: {type(exc).__name__}: {reason}") from exc

    if data is None:
        raise SuiteError(f"{path}: file is empty")
    if not isinstance(data, dict):
        raise SuiteError(f"{path}: top level must be a mapping with 'suite' and 'tests'")

    try:
        return TestSuite.model_validate(data)
    except ValidationError as exc:
        lines = _describe(exc.errors(), data)
        raise SuiteError("\n  ".join([f"{path}: invalid test suite", *lines])) from exc


def _describe(errors: list[ErrorDetails], data: dict[Any, Any]) -> list[str]:
    """One line per problem: which test, which field, what is wrong."""
    # An id that itself failed validation can't be used to point at its test.
    locs = [e["loc"] for e in errors]
    bad_ids = {loc[1] for loc in locs if loc[:1] == ("tests",) and loc[2:] == ("id",)}

    lines = []
    for error in errors:
        loc = error["loc"]
        parts = []
        if len(loc) > 1 and loc[0] == "tests" and isinstance(loc[1], int):
            index, loc = loc[1], loc[2:]
            entry = data["tests"][index]
            if index not in bad_ids and isinstance(entry, dict) and "id" in entry:
                parts.append(f"test '{entry['id']}'")
            else:
                parts.append(f"tests entry #{index + 1}")
        if loc:
            field = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in loc)
            parts.append(field.removeprefix("."))
        parts.append(error["msg"].removeprefix("Value error, "))
        lines.append(": ".join(parts))
    return lines
