# Build team upgrade

## Confirmed
- The judge fails a PR only for the blockers in [CLAUDE.md](../../CLAUDE.md). The rest become issues.
- Every agent keeps its current model.
- Stress and calibration tests are marked `slow`. CI on PRs and on `main` skips them, and
  `nightly.yml` runs everything by calling `ci.yml`, so the setup exists once.
- The CI job names stay the same, as branch protection requires them.
- `./scripts/verify.sh` still runs every test, so the verifier sees the slow ones before a PR.

## Rejected
- Marking all process tests slow to save more time: they guard against leftover processes
  and wrong exit codes.
- Marking the only tests of a version that never loads, and of Ctrl+C with agents that refuse
  to stop: same reason. One case of the first stays fast.

## Next
- Decide on `pytest-xdist` as a dev dependency. The marker alone may not get every job under
  2 minutes. On a laptop, 4 workers cut the whole suite from 187 s to 111 s.
