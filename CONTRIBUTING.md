# Contributing to AgentTrial

Thanks for helping. This project is early, so small, focused PRs are the best way in.

## Setup

```bash
uv sync
uv run pre-commit install
./scripts/verify.sh
```

## How work flows

1. Pick an issue (start with `good first issue`) and comment that you're on it.
2. Branch from `main`, keep the PR small (aim for under ~400 changed lines).
3. Open a PR that says `Closes #<issue>` and fills in the template.
4. CI must be green and a maintainer reviews and merges your PR. We squash-merge.
   Maintainers' own PRs skip the review and auto-merge when CI passes.

## Rules

- **PR titles use conventional commits:** `feat(runner): add parallel runs`,
  `fix(verdict): handle zero runs`, `docs: ...`, `test: ...`, `chore: ...`.
- **Engine changes need tests** (format, runner, evals, verdict, diff).
- **Big design changes need an ADR** in `docs/adr/`. Open an issue first.
- **Maintainer PRs auto-merge once CI passes**, including changes to `tests/acceptance/`.
  In PRs from other contributors, a maintainer reviews `tests/acceptance/` changes.
- **Questions go to GitHub Discussions**, bugs and features to issues.

## AI-assisted contributions

Welcome, as long as you understand and have tested every line you submit.
Say in the PR if an AI tool wrote most of it. Agents follow [CLAUDE.md](CLAUDE.md).
