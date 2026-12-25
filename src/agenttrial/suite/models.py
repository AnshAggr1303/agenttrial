"""What "good" looks like: the shape of a tests.yaml file.

The runner and evaluators read these objects. See docs/specs/003-test-suite.md.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

# With 10, even 10/10 against 10/10 can't give NO_CHANGE (see ADR-0002).
DEFAULT_RUNS = 20

# Strict: "4" or true in a file is a mistake, not a number to guess at.
_Runs = Annotated[int, Field(strict=True, ge=1, le=1000)]

# Like ToolCall.name: an empty name could never match a call.
_ToolName = Annotated[str, Field(min_length=1)]


def repeated_ids(ids: Iterable[str]) -> list[str]:
    """Each id that appears more than once, listed once."""
    return [i for i, n in Counter(ids).items() if n > 1]


class _Model(BaseModel):
    # A misspelled field would silently skip a check: fail loudly instead.
    model_config = ConfigDict(extra="forbid")


class _Message(_Model):
    role: Literal["user", "agent", "system"]
    text: str


class _Defaults(_Model):
    runs: _Runs | None = None


# List fields are strict: lax mode also takes a set (YAML's !!set), which has no order
# and can't be indexed when reporting errors. Items are still validated as usual.
class Expect(_Model):
    tools_in_order: list[_ToolName] = Field(default_factory=list, strict=True)
    tools_not_called: list[_ToolName] = Field(default_factory=list, strict=True)
    max_tool_calls: int | None = Field(default=None, strict=True, ge=0)
    args: dict[_ToolName, dict[str, Any]] = Field(default_factory=dict)  # tool name -> its args
    reply_contains: list[str] = Field(default_factory=list, strict=True)  # matched ignoring case

    @model_validator(mode="after")
    def _tool_cannot_be_both(self) -> Self:
        both = sorted(set(self.tools_in_order) & set(self.tools_not_called))
        if both:
            raise ValueError(f"tools in both tools_in_order and tools_not_called: {both}")
        return self


class TestCase(_Model):
    __test__: ClassVar[bool] = False  # stops pytest collecting it because of its name

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    input: str | None = None
    messages: list[_Message] | None = Field(default=None, strict=True, min_length=1)
    expect: Expect | None = None
    judge: str | None = None
    runs: _Runs | None = None

    # Private so the suite's default never looks like something the user wrote.
    _default_runs: int = PrivateAttr(default=DEFAULT_RUNS)

    @model_validator(mode="after")
    def _input_or_messages(self) -> Self:
        if (self.input is None) == (self.messages is None):
            raise ValueError("a test needs exactly one of input or messages")
        return self

    @property
    def effective_runs(self) -> int:
        return self._default_runs if self.runs is None else self.runs


class TestSuite(_Model):
    __test__: ClassVar[bool] = False  # stops pytest collecting it because of its name

    suite: str = Field(min_length=1)
    defaults: _Defaults | None = None
    tests: list[TestCase] = Field(strict=True, min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        repeated = repeated_ids(case.id for case in self.tests)
        if repeated:
            raise ValueError(f"duplicate test id: {', '.join(repeated)}")
        return self

    @model_validator(mode="after")
    def _pass_down_default_runs(self) -> Self:
        runs = self.defaults.runs if self.defaults else None
        # Copy first: the caller may reuse a TestCase object in another suite.
        self.tests = [case.model_copy() for case in self.tests]
        for case in self.tests:
            case._default_runs = DEFAULT_RUNS if runs is None else runs
        return self
