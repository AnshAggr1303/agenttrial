"""What `diff_paths` gives back (spec 007): one PathDiff per test."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathStat(_Model):
    """A version's most common path: the tool names of a run, in call order."""

    path: list[str]
    share: float  # of the valid runs
    count: int


class PathOp(_Model):
    """One step from the old path to the new one."""

    op: Literal["equal", "delete", "insert", "replace"]
    tools: list[str]  # for insert the new tools, otherwise the old ones
    new_tools: list[str] | None = None  # for replace only


class ToolRate(_Model):
    """The fraction of valid runs that called a tool at least once."""

    tool: str
    old_rate: float
    new_rate: float
    change: float  # new minus old


class PathDiff(_Model):
    test_id: str
    top_old: PathStat | None  # None: no valid runs
    top_new: PathStat | None
    ops: list[PathOp]
    tool_rates: list[ToolRate]  # largest change first
    notable: list[str]  # plain English, most important first
    summary: str  # the first notable line's action, or whether the top path changed
    old_valid: int
    new_valid: int
    old_errors: int  # crashed runs: in no path, rate or average
    new_errors: int
