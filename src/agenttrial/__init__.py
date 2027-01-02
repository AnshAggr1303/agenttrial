"""AgentTrial: put every agent change on trial."""

from agenttrial.adapters import (
    AgentRun,
    AgentRunError,
    RunInfo,
    agent,
    current_run,
    record_usage,
    tool,
)
from agenttrial.diff import PathDiff, diff_paths
from agenttrial.evals import (
    AnthropicJudge,
    CheckResult,
    Judge,
    JudgeResult,
    RunScore,
    ScoreReport,
    TestScores,
    score_results,
)
from agenttrial.format import (
    SCHEMA_VERSION,
    Conversation,
    Outcome,
    TokenUsage,
    ToolCall,
    Turn,
)
from agenttrial.runner import RunResults, TestRuns, run_suite
from agenttrial.suite import Expect, SuiteError, TestCase, TestSuite, load_suite
from agenttrial.verdict import SuiteVerdict, TestVerdict, decide

__version__ = "0.1.0a1"

__all__ = [
    "SCHEMA_VERSION",
    "AgentRun",
    "AgentRunError",
    "AnthropicJudge",
    "CheckResult",
    "Conversation",
    "Expect",
    "Judge",
    "JudgeResult",
    "Outcome",
    "PathDiff",
    "RunInfo",
    "RunResults",
    "RunScore",
    "ScoreReport",
    "SuiteError",
    "SuiteVerdict",
    "TestCase",
    "TestRuns",
    "TestScores",
    "TestSuite",
    "TestVerdict",
    "TokenUsage",
    "ToolCall",
    "Turn",
    "__version__",
    "agent",
    "current_run",
    "decide",
    "diff_paths",
    "load_suite",
    "record_usage",
    "run_suite",
    "score_results",
    "tool",
]
