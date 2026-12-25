"""Verdict engine (spec 006): regression, improvement, no change, or run more."""

from agenttrial.verdict.decide import decide
from agenttrial.verdict.models import SuiteVerdict, TestVerdict, VersionStats

__all__ = ["SuiteVerdict", "TestVerdict", "VersionStats", "decide"]
