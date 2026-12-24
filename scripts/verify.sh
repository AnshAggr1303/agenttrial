#!/usr/bin/env bash
# One command for every quality gate. Used by CI, the verifier agent and hooks.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
