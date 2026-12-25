"""Evaluators (spec 005): score every run with rule checks and an optional LLM judge."""

from agenttrial.evals.judge import AnthropicJudge, Judge
from agenttrial.evals.models import CheckResult, JudgeResult, RunScore, ScoreReport, TestScores
from agenttrial.evals.score import score_results

__all__ = [
    "AnthropicJudge",
    "CheckResult",
    "Judge",
    "JudgeResult",
    "RunScore",
    "ScoreReport",
    "TestScores",
    "score_results",
]
