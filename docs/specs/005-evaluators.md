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
    `error` starting `"judge: "`. If a check failed, the run is still `"fail"`, with the same
    `error`: a judge outage must not turn failures into errors (spec 006, rule 13). One bad judge call never stops scoring.

## Rules: judge

11. `Judge` protocol: `async def grade(self, rubric: str, conversation: Conversation) ->
    JudgeResult`. Any object with this method works (tests use fakes; CI never hits the network).
12. Cache: key = sha256 of (judge identity string, rubric, conversation JSON without `id`,
    `run_index`, timings and cost). Stored as JSON under `cache_dir/judge/`. A hit skips the
    call. Count calls and hits in the report.
13. `AnthropicJudge(model="claude-haiku-5-5", api_key=None)` (any model id works): reads
    `ANTHROPIC_API_KEY` from the environment when `api_key` is None, asks the model for a
    strict JSON `{"passed": bool, "reason": str}`, and lives behind an optional extra:
    `pip install anthropic`. Importing agenttrial must not require the
    `anthropic` package. Never log the key or full transcripts above DEBUG.
14. At most `concurrency` judge calls at once.

## Details settled before building

These fill gaps in the rules above; they don't change them.

- **Checks:** each rule gives at most one `CheckResult`, named after its `expect` field, in
  the order of rules 1-5. An empty list or mapping counts as not present; `max_tool_calls: 0`
  is present. `detail` is `""` when there is nothing to say.
  - A tool listed twice in `tools_in_order` must be called twice.
  - `args: {refund: {}}` only asks for at least one call to `refund`.
  - With no agent turn, `reply_contains` fails.
- **Input:** results for a test that isn't in the suite, or an invalid `concurrency`, raise
  `ValueError` before any judge call. A `judge` without a `grade` method raises `TypeError`.
  Tests of the suite that have no entry in the results are left out of the report.
- **Judge calls:** the judge is asked even if a check failed, so its reason is always there.
  If it errors, a failed check still makes the run a fail (rule 10). `judge_calls` counts
  calls that raised too. Cancelling `score_results` raises `CancelledError` as usual.
- **Judge identity:** an optional `identity: str` attribute of the judge. It must change
  whenever the same input could be graded differently (model, prompt). A judge without one
  is never cached: two differently set up judges would otherwise share their answers.
- **Cache key:** only the Conversation's own fields are left out: `id`, `run_index`,
  `cost_usd`, and `started_ms` and `latency_ms` of turns and tool calls. Keys with those
  names inside a tool's `args` or `result` stay in, and so do `agent_version` and tokens.
- **Cache use:** identical runs judged at the same time make one call; the others are hits.
  Errors are never cached. A damaged or unreadable entry is a miss, and a cache that can't
  be written is logged by error type only: neither stops scoring. An entry holds only
  `passed`, never the conversation, the rubric or the judge's reason, which may quote them. So
  after a hit from disk, `reason` is `""`. Runs that share one call keep its reason. An entry
  of an older version, which still has a reason, counts as a miss and is overwritten.
  (Changed 2027-01-01, ADR-0003)
- **`AnthropicJudge`:** a missing package (`ImportError` naming the extra) or key
  (`ValueError` naming `ANTHROPIC_API_KEY`) is reported when it is created. It calls
  `anthropic.AsyncAnthropic(...).messages.create(...)`. The conversation is passed as data
  the model must not take instructions from, without `agent_version`, so that the judge
  can't favour one. A refusal, a cut-off reply or JSON of another shape raises.
- **Empty values:** a `judge` rubric that is empty or only whitespace counts as no judge. An
  `identity` that isn't a non-empty `str` counts as none: nothing is cached. `args` values
  are compared with Python's `==`, so `1`, `1.0` and `true` are equal.
- **Judge failures:** a `CancelledError` the judge raises while nobody cancelled
  `score_results` is an error of that run. If a call shared by identical runs fails, each
  waiting run asks for itself, and those count as calls.
- **Reply:** one Markdown code fence around the whole JSON is accepted.

## Out of scope

Verdicts and statistics (Module 6), path diff (Module 7), the CLI, judge calibration.

## Done when

Every rule has an acceptance test (fake judges only, no network), the example works with
the PayEase sample conversations, and `./scripts/verify.sh` passes.
