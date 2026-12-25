# Spec 005: Evaluators (Module 5)

**Goal:** score every run. Each Conversation from the runner gets a pass, fail or error,
with the reason, using the test's `expect` rules and an optional LLM judge.

## Example

```python
results = await agenttrial.run_suite(suite, old=bot_v1, new=bot_v2)
scores = await agenttrial.score_results(results, suite, judge=my_judge)  # judge optional
s = scores.tests["refund_failed_payment"]
s.old  # list[RunScore], one per run, ordered by run_index
s.new
s.new[3].status  # "pass" | "fail" | "error"
s.new[3].checks
# [CheckResult(name="tools_in_order", passed=False,
#              detail="missing check_txn_status before refund")]
```

## What to build

- `src/agenttrial/evals/models.py`: `CheckResult` (`name`, `passed`, `detail`),
  `JudgeResult` (`passed`, `reason`), `RunScore` (`test_id`, `version`, `run_index`,
  `status`, `checks`, `judge: JudgeResult | None`, `error: str | None`), `TestScores`
  (`test_id`, `old`, `new`), `ScoreReport` (`tests: dict[str, TestScores]`, `judge_calls`,
  `judge_cache_hits`).
- `src/agenttrial/evals/rules.py`: one function per `expect` rule.
- `src/agenttrial/evals/judge.py`: the `Judge` protocol, a disk cache, and `AnthropicJudge`.
- `src/agenttrial/evals/score.py`: `async def score_results(results, suite, *, judge=None,
  concurrency=5, cache_dir=".agenttrial/cache") -> ScoreReport`.
- Export the public models, `Judge`, `AnthropicJudge` and `score_results`.

## Rules: checks (deterministic, no network)

1. `tools_in_order`: the listed tools appear in `conversation.tool_path` in that order
   (other calls may come between). Detail names the first missing or out-of-order tool.
2. `tools_not_called`: none of these tools appear. Detail names the ones that did.
3. `max_tool_calls`: `len(tool_path) <= max`. Detail gives the actual count.
4. `args`: for each tool, at least one call to it has every listed key with an equal value
   (extra keys allowed). Detail shows the closest call's differing keys.
5. `reply_contains`: every listed string appears, case-insensitive, in the text of the
   **last agent turn**.
6. Only rules present in `expect` are checked. No `expect` and no `judge` means the run
   passes if it didn't error.

## Rules: status

7. An errored Conversation (`outcome.ended_by == "error"`) gets `status="error"`, no checks
   run, `error` copied. Errors are never counted as fails; the verdict engine treats them apart.
8. Otherwise `status="pass"` only if every check passes **and** the judge (when the test has
   `judge` and a judge was given) passes. Else `"fail"`.
9. If a test has `judge` but `score_results` got no judge, skip judging and add a
   `CheckResult(name="judge", passed=True, detail="skipped: no judge configured")`.
10. If the judge raises or returns something unusable, that run gets `status="error"` with
    `error` starting `"judge: "`. One bad judge call never stops scoring.

## Rules: judge

11. `Judge` protocol: `async def grade(self, rubric: str, conversation: Conversation) ->
    JudgeResult`. Any object with this method works (tests use fakes; CI never hits the network).
12. Cache: key = sha256 of (judge identity string, rubric, conversation JSON without `id`,
    `run_index`, timings and cost). Stored as JSON under `cache_dir/judge/`. A hit skips the
    call. Count calls and hits in the report.
13. `AnthropicJudge(model="claude-haiku-5-5", api_key=None)` (any model id works): reads
    `ANTHROPIC_API_KEY` from the environment when `api_key` is None, asks the model for a
    strict JSON `{"passed": bool, "reason": str}`, and lives behind an optional extra:
    `pip install agenttrial[anthropic]`. Importing agenttrial must not require the
    `anthropic` package. Never log the key or full transcripts above DEBUG.
14. At most `concurrency` judge calls at once.

## Out of scope

Verdicts and statistics (Module 6), path diff (Module 7), the CLI, judge calibration.

## Done when

Every rule has an acceptance test (fake judges only, no network), the example works with
the PayEase sample conversations, and `./scripts/verify.sh` passes.
