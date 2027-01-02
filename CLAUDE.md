# AgentTrial: rules for every agent

AgentTrial runs an AI agent many times on an old and a new version and gives one
verdict per test: real regression, noise, or run more. Read
`docs/adr/` before changing a design decision.

## Layout
- `src/agenttrial/format/` common format (Module 1). Everything reads this.
- `src/agenttrial/{adapters,suite,runner,evals,verdict,diff,cli}/` the other modules.
- `tests/` mirrors `src/`. `tests/acceptance/` belongs to the eval designer.
- `docs/tasks/<feature>.md` one short page per feature: confirmed, rejected, next.
- `examples/payease/` the demo agent and its sample conversations.

## Commands
- `uv sync` install, `./scripts/verify.sh` run every gate (ruff, pyright, pytest).
- A task is not done until `./scripts/verify.sh` passes.
- Fast tests: `uv run pytest -q -m "not slow"`. PR CI runs only these, a nightly run does all.
- Mark stress and calibration tests `@pytest.mark.slow`.
- Stress tests: at most 2,000 runs, write to a temp dir, and delete it in a finally block.

## Code style
- Python 3.11+, async-first inside, typed everywhere, Pydantic v2 models.
- Small, readable comments that say why, not what.
- Only names exported from `agenttrial/__init__.py` are public API.
- No new runtime dependency without an issue that explains why.
- Never log or store API keys. Read them from env vars only.

## How we work
- The orchestrator splits an issue into small tasks; each task owns its files.
- The eval designer writes `tests/acceptance/` tests before any code.
- Workers never edit `tests/acceptance/` and never weaken a test to make it pass.
- The verifier runs `./scripts/verify.sh`; the judge grades against the tests and spec.
- Two fix loops at most, then stop and report to the human.
- Blockers: a wrong verdict or exit code, a key leak, a crash, a leftover process, a failing
  test or a false statement in the user docs. For anything else, open an issue and carry on.
- Keep `docs/tasks/<feature>.md` up to date as decisions are made, and commit it with the feature.
- Ask the human questions in one batch, each with a recommended default.
- Lanes: a session edits only the folders its spec names, plus its own `docs/tasks/` page.
- State each rule in one place (usually `docs/`). Elsewhere, link to it instead of
  restating it.
- Never push to `main`. Don't change `.github/`, `.claude/` or `CLAUDE.md` unless the task asks.
- Before opening a PR, update from `main` and rerun the fast tests.
- After the verifier and judge both PASS: open a PR with `gh pr create` (put the judge's
  verdict in the body), then `gh pr merge --auto --squash`. GitHub merges it once CI is green.
- PR titles use conventional commits: `feat(runner): ...`.
- After the merge, remove the feature's worktrees and local branches, never with
  `git worktree remove --force`. A squash merge leaves branches looking unmerged, so first check
  that the PR is merged and its head (`gh pr view <pr> --json state,headRefOid`) contains the
  branch tip. If not, keep the branch and its worktree and list them for the human.
