# Spec 002: SDK adapters (Module 2)

**Goal:** a developer adds two decorators to their agent, and AgentTrial can both
**call** it with a test input and **record** what happened as a `Conversation`
(the common format, ADR-0001).

## Example

```python
import agenttrial


@agenttrial.tool
def check_txn_status(txn_id: str) -> dict:
    return payments_api.status(txn_id)


@agenttrial.tool
async def refund(txn_id: str, amount: int) -> dict:
    return await payments_api.refund(txn_id, amount)


@agenttrial.agent(version="v2-shorter-prompt")
async def payease_bot(messages: list[dict]) -> str:
    ...  # the developer's normal agent code
    agenttrial.record_usage(input_tokens=812, output_tokens=64, cost_usd=0.0031)
    return reply


conv = await payease_bot.run([{"role": "user", "text": "My payment failed"}])
# conv is a Conversation: user turn, agent turn with both tool calls in order,
# tokens, cost, latency, outcome
```

## What to build

- `src/agenttrial/adapters/recorder.py`: a recorder held in a `contextvars.ContextVar`,
  so parallel runs never mix up their tool calls.
- `src/agenttrial/adapters/sdk.py`: `tool`, `agent`, `record_usage`.
- Export `tool`, `agent`, `record_usage`, `AgentRun` (the type `agent` returns),
  `AgentRunError` (a `RuntimeError`, see rule 5), `current_run` and `RunInfo` (rule 10)
  from `agenttrial/__init__.py`.

## Rules

1. `@agenttrial.tool` works on sync **and** async functions and keeps their name,
   signature and return value. Outside a recorded run it does nothing extra.
   A sync function that returns a coroutine (e.g. an async function behind a plain
   `functools.wraps` decorator) counts as async, for tools and agents.
2. Inside a run, every tool call is recorded in call order with `name` (the function
   name, or `@agenttrial.tool(name="...")`), keyword-bound `args`, `result`, and
   `latency_ms`. If the tool raises, record `error` as `"<Type>: <message>"` and
   re-raise the original exception unchanged.
3. `@agenttrial.agent(version=...)` requires a non-empty version. The wrapped function
   takes `messages: list[dict]` (`{"role", "text"}`) and returns the reply `str`; sync or
   async. Calling it directly still works exactly like the original function.
4. `.run(messages, *, test_id=None, run_index=None) -> Conversation` (async) calls the
   agent and returns a valid `Conversation`: the input messages as user/system turns, then
   one agent turn holding the reply text, all tool calls, summed tokens, latency, and
   `outcome.ended_by = "agent"`.
   Latency is the agent's own time, without waiting for a free worker thread.
5. If the agent raises, `.run` does **not** raise: it returns a Conversation with
   `outcome.ended_by = "error"` and `error = "<Type>: <message>"`, keeping any tool calls
   recorded before the crash.
   This includes a `CancelledError` the agent raises itself; if the caller cancels the
   run, `.run` raises `CancelledError` as usual. The two are told apart by who asked for
   the cancellation, whatever the agent does inside (e.g. handle a failed `TaskGroup`).
   If the agent could not be started at all, because the event loop's thread pool is shut
   down, breaks or can't start a thread, `.run` raises `AgentRunError`: the agent did not
   crash. This includes a run that was still waiting for a thread at that moment.
6. `agenttrial.record_usage(input_tokens=..., output_tokens=..., cost_usd=...,
   simulated=False)` adds to the current run; calling it several times sums. Outside a run
   it is a no-op. An invalid value drops that whole report with a warning.
   `simulated=True` says that the cost is made up: `Conversation.cost_simulated` is True if
   any report of the run that carried a cost was simulated. Tokens alone don't set it.
7. Recording must never break the agent: a bug in recording is logged with `logging`,
   not raised into user code. Tool results that aren't JSON-serializable are stored as
   `repr(...)`.
8. 20 concurrent `.run` calls (via `asyncio.gather`) each return only their own tool calls.
9. No API keys or secrets are logged. No new runtime dependency.
10. `agenttrial.current_run() -> RunInfo | None` says which run the code is in: None outside
    a run; inside an agent or tool (sync, async, threads, child tasks) a read-only `RunInfo`
    with `test_id: str | None` and `run_index: int | None`, as given to `.run` or by
    `run_suite` (both None if none were given). A nested run sees its own, and the outer one
    comes back afterwards. It is for seeding and logging: an agent that behaves differently
    per test makes the verdict meaningless.

## Out of scope

Auto-wrapping OpenAI/Anthropic clients, LangGraph, OpenTelemetry and Langfuse import,
tool replay. Leave a clear seam in `recorder.py` for replay (a hook point), but don't build it.

## Done when

The example above works in a test, every rule has an acceptance test, and
`./scripts/verify.sh` passes.
