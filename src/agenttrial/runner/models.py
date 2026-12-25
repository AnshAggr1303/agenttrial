"""What a suite run produced (spec 004): every Conversation, old and new.

The verdict engine reads these objects.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from agenttrial.format import Conversation

StoppedReason = Literal["budget", "cancelled"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TestRuns(_Model):
    __test__: ClassVar[bool] = False  # stops pytest collecting it because of its name

    test_id: str
    old: list[Conversation]  # ordered by run_index, like `new`
    new: list[Conversation]


class RunResults(_Model):
    run_id: str
    started_at: AwareDatetime  # UTC, like finished_at
    finished_at: AwareDatetime
    old_version: str
    new_version: str
    tests: dict[str, TestRuns]  # by test id
    total_cost_usd: float = Field(ge=0)
    stopped_reason: StoppedReason | None  # None = every run was made
