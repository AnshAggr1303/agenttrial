# Release

## Confirmed
- The release tag is `v` + the version. The workflow stops unless the tag, the package version
  and `__version__` match.
- PyPI trusted publishing with the environment `pypi`, no API tokens.
- The wheel that is tested is the one that is published.
- The README installs from PyPI. [docs/ci.md](../ci.md) keeps the install from GitHub.

## Rejected
- Nothing yet.

## Next
The human:
1. Adds the pending trusted publisher on PyPI: project `agenttrial-ai`, owner `AnshAggr1303`,
   repository `agenttrial`, workflow `release.yml`, environment `pypi`.
2. Publishes a GitHub release with the tag `v0.1.0a1`, marked as a pre-release.
