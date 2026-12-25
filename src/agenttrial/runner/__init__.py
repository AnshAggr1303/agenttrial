"""Module 4: run every test of a suite on the old and the new version of an agent."""

from agenttrial.runner.models import RunResults, TestRuns
from agenttrial.runner.runner import run_suite
from agenttrial.runner.store import load_results

__all__ = ["RunResults", "TestRuns", "load_results", "run_suite"]
