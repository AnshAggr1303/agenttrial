"""The PayEase support bot, old and new version.

Simulated by default. Set PAYEASE_BRAIN=anthropic to use Claude instead.
"""

from __future__ import annotations

import os
from pathlib import Path

from brains import AnthropicBrain, Messages, Profile, SimulatedBrain
from tools import fresh_bank

import agenttrial

BRAIN = os.environ.get("PAYEASE_BRAIN") or "simulated"

_V1 = Profile(
    version="v1",
    check_first=0.97,
    balance_right=0.995,
    debit_right=0.85,
    refunds_unchecked=False,
    prompt_tokens=900,
)
# The shorter prompt: cheaper, but it lost the rule to check before refunding.
_V2 = Profile(
    version="v2-shorter-prompt",
    check_first=0.50,
    balance_right=0.99,
    debit_right=0.75,
    refunds_unchecked=True,
    prompt_tokens=600,
)


def _brain(prompt: str, profile: Profile) -> SimulatedBrain | AnthropicBrain:
    if BRAIN == "simulated":
        return SimulatedBrain(profile)
    if BRAIN == "anthropic":
        return AnthropicBrain(prompt_file=Path(__file__).parent / "prompts" / prompt)
    raise ValueError(f"PAYEASE_BRAIN must be 'simulated' or 'anthropic', not {BRAIN!r}")


_old, _new = _brain("v1.md", _V1), _brain("v2.md", _V2)


@agenttrial.agent(version=_V1.version)
async def v1(messages: Messages) -> str:
    with fresh_bank() as bank:
        return await _old.reply(messages, bank)


@agenttrial.agent(version=_V2.version)
async def v2(messages: Messages) -> str:
    with fresh_bank() as bank:
        return await _new.reply(messages, bank)
