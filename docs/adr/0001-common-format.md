# ADR-0001: One common format for every conversation

**Status:** Accepted · **Date:** 2026-12-25

## Context
Agents are built many ways (raw SDK calls, LangGraph, voice stacks, traces from
Langfuse or OpenTelemetry). If every module had to understand every source, we
would write each feature five times.

## Decision
Every run becomes a `Conversation` (`src/agenttrial/format/models.py`):
turns, tool calls in order, timings, tokens, outcome, cost. Adapters convert
into it; the runner, evaluators, verdict engine and path diff only read it.

- Tool calls live inside the agent turn that made them, so their order is kept.
- `agent_version` is on every conversation, so old and new can be compared.
- Tool `result` is always stored, so runs can be replayed later.
- `mode` (`text` | `voice`) exists from day one; voice adds fields later.
- Unknown fields are rejected, so adapter bugs fail early.
- `schema_version` lets stored data be migrated when the format changes.

## Alternatives
- **Store OpenTelemetry spans directly.** Rejected: spans are a timing tree, not
  a conversation. We import OTel through an adapter instead.
- **Loose dicts.** Rejected: no validation, bugs show up late in the verdict.

## Consequences
Adapters do the conversion work. Changing the format means bumping
`schema_version` and adding a migration.
