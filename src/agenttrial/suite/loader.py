"""Read a tests.yaml file into a TestSuite, or explain what is wrong with it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from pydantic_core import ErrorDetails

from agenttrial.suite.models import TestSuite, repeated_ids


class SuiteError(Exception):
    """A tests.yaml file that can't be loaded. The message is meant for the user."""


def read_yaml(path: str | Path) -> tuple[str, Any]:
    """The file's name for messages, and its content, read strictly. Raises SuiteError."""
    # A path with a null byte or a lone surrogate can't be printed as it is.
    name = str(path) if str(path).isprintable() else repr(str(path))
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteError(f"{name}: cannot read file: {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise SuiteError(f"{name}: not valid UTF-8 at byte {exc.start}") from exc
    except ValueError as exc:  # the OS was never asked: the path itself is impossible
        raise SuiteError(f"{name}: cannot read file: {exc}") from exc

    return name, _parse(name, text)


def load_suite(path: str | Path) -> TestSuite:
    """Load and validate a test suite file. Every failure raises SuiteError."""
    name, data = read_yaml(path)
    if data is None:
        raise SuiteError(f"{name}: file is empty")
    if not isinstance(data, dict):
        raise SuiteError(f"{name}: top level must be a mapping with 'suite' and 'tests'")

    try:
        return TestSuite.model_validate(data)
    except ValidationError as exc:
        lines = _describe(exc.errors(), data)
        raise SuiteError("\n  ".join([f"{name}: invalid test suite", *lines])) from exc


def _parse(name: str, text: str) -> Any:
    """safe_load the text, after checking for what safe_load would silently accept."""
    try:
        # safe_load keeps the last of two equal keys, so look at the node tree first.
        problems = _node_problems(yaml.compose(text, Loader=yaml.SafeLoader))
        if not problems:
            return yaml.safe_load(text)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark or exc.context_mark
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        what = ", ".join(part for part in (exc.context, exc.problem) if part)
        raise SuiteError(f"{name}: invalid YAML{where}: {what}") from exc
    except Exception as exc:
        # PyYAML also leaks plain ValueError, KeyError and others for bad values.
        reason = " ".join(str(exc).split())
        raise SuiteError(f"{name}: invalid YAML: {type(exc).__name__}: {reason}") from exc
    raise SuiteError("\n  ".join([f"{name}: invalid YAML", *problems]))


def _node_problems(root: yaml.Node | None) -> list[str]:
    """Repeated keys and self-containing values, one line each."""
    labels = _test_labels(root)
    problems: list[str] = []
    # Aliases share nodes: visiting each once keeps this linear, and a node met again
    # while still open contains itself.
    seen: set[int] = set()
    still_open: set[int] = set()

    def visit(node: yaml.Node, where: str) -> None:
        where = labels.get(id(node), where)
        if id(node) in still_open:
            line = node.start_mark.line + 1
            problems.append(f"{where}line {line}: an alias makes this value contain itself")
            return
        if id(node) in seen:
            return
        seen.add(id(node))
        still_open.add(id(node))
        if isinstance(node, yaml.MappingNode):
            keys: set[tuple[str, str]] = set()
            for key, value in node.value:
                if isinstance(key, yaml.ScalarNode):
                    if (key.tag, key.value) in keys:
                        line = key.start_mark.line + 1
                        problems.append(f"{where}line {line}: repeated key {key.value!r}")
                    keys.add((key.tag, key.value))
                visit(key, where)
                visit(value, where)
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                visit(item, where)
        still_open.remove(id(node))

    if root is not None:
        visit(root, "")
    return problems


def _test_labels(root: yaml.Node | None) -> dict[int, str]:
    """How to refer to each entry under `tests`, keyed by the identity of its node."""
    labels: dict[int, str] = {}
    for tests in _values(root, "tests"):
        if isinstance(tests, yaml.SequenceNode):
            for number, entry in enumerate(tests.value, start=1):
                ids = _values(entry, "id")
                # With two `id` keys there is no telling which one the user meant.
                if len(ids) == 1 and isinstance(ids[0], yaml.ScalarNode):
                    labels[id(entry)] = f"test {ids[0].value!r}: "
                else:
                    labels[id(entry)] = f"tests entry #{number}: "
    return labels


def _values(node: yaml.Node | None, name: str) -> list[yaml.Node]:
    """Every value written under this key, if the node is a mapping."""
    if not isinstance(node, yaml.MappingNode):
        return []
    return [value for key, value in node.value if key.value == name]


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
        message = error["msg"].removeprefix("Value error, ")
        # pydantic points at a bad dict key with (..., key, "[key]").
        if len(loc) > 1 and loc[-1] == "[key]" and error["type"] != "extra_forbidden":
            loc, message = loc[:-2], f"key {loc[-2]!r}: {message}"
        if loc:
            field = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in loc)
            parts.append(field.removeprefix("."))
        parts.append(message)
        lines.append(": ".join(parts))

    # The model looks for duplicate ids only once every field is valid. An error
    # without a location is that check itself, so don't repeat it.
    tests = data.get("tests")
    if all(locs) and isinstance(tests, list):
        ids = (
            entry["id"]
            for index, entry in enumerate(tests)
            if index not in bad_ids and isinstance(entry, dict) and isinstance(entry.get("id"), str)
        )
        if repeated := repeated_ids(ids):
            lines.append(f"duplicate test id: {', '.join(repeated)}")
    return lines
