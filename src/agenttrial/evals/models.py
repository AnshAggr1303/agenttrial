"""The scores of a suite run (spec 005): pass, fail or error for every Conversation.

The verdict engine reads these objects.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CheckResult(_Model):
    name: str
    passed: bool
    detail: str = ""


class JudgeResult(_Model):
    # Strict: a model answering 1 or "yes" must not be read as a verdict.
    passed: bool = Field(strict=True)
    reason: str = Field(strict=True)


class RunScore(_Model):
    test_id: str
    version: str  # the agent's version, like Conversation.agent_version
    run_index: int
    status: Literal["pass", "fail", "error"]  # errors are not fails
    checks: list[CheckResult]
    judge: JudgeResult | None = None
    error: str | None = None


class TestScores(_Model):
    __test__: ClassVar[bool] = False  # stops pytest collecting it because of its name

    test_id: str
    old: list[RunScore]  # ordered by run_index, like `new`
    new: list[RunScore]


class ScoreReport(_Model):
    tests: dict[str, TestScores]  # by test id
    judge_calls: int = Field(ge=0)
    judge_cache_hits: int = Field(ge=0)
