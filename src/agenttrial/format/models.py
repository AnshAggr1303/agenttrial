"""One shape for every conversation, text or voice.

Adapters turn any agent's run into a Conversation. The runner, evaluators,
verdict engine and path diff only ever read this shape. See docs/adr/0001.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1


class _Model(BaseModel):
    # Unknown fields are a bug in an adapter: fail loudly, early.
    model_config = ConfigDict(extra="forbid")


class ToolCall(_Model):
    name: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None  # kept so a run can be replayed without the real API
    error: str | None = None
    latency_ms: int | None = Field(default=None, ge=0)


class TokenUsage(_Model):
    input: int = Field(ge=0)
    output: int = Field(ge=0)

    @property
    def total(self) -> int:
        return self.input + self.output


class Turn(_Model):
    role: Literal["user", "agent", "system"]
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)  # in the order they ran
    started_ms: int | None = Field(default=None, ge=0)  # time since the conversation began
    latency_ms: int | None = Field(default=None, ge=0)
    tokens: TokenUsage | None = None  # None = the agent didn't report it

    @model_validator(mode="after")
    def _only_agents_call_tools(self) -> Self:
        if self.tool_calls and self.role != "agent":
            raise ValueError("only agent turns can have tool calls")
        return self


class Outcome(_Model):
    ended_by: Literal["user", "agent", "error", "max_turns"]
    error: str | None = None

    @model_validator(mode="after")
    def _error_needs_message(self) -> Self:
        if self.ended_by == "error" and not self.error:
            raise ValueError("a conversation that ended in an error needs an error message")
        return self


class Conversation(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: str = Field(min_length=1)
    mode: Literal["text", "voice"] = "text"
    agent_version: str = Field(min_length=1)  # which version produced it: old vs new
    test_id: str | None = None
    run_index: int | None = Field(default=None, ge=0)
    turns: list[Turn] = Field(min_length=1)
    outcome: Outcome
    cost_usd: float | None = Field(default=None, ge=0)
    cost_simulated: bool = False  # some of cost_usd is made up, not billed

    @property
    def tool_path(self) -> list[str]:
        """Tool names in call order. Path diff compares these."""
        return [call.name for turn in self.turns for call in turn.tool_calls]

    @property
    def errored(self) -> bool:
        """True if the run crashed. Crashes are counted apart from wrong answers."""
        return self.outcome.ended_by == "error"

    @property
    def total_tokens(self) -> int | None:
        """Sum of reported tokens, or None if no turn reported any."""
        reported = [t.tokens.total for t in self.turns if t.tokens is not None]
        return sum(reported) if reported else None

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, data: str | bytes) -> Conversation:
        return cls.model_validate_json(data)
