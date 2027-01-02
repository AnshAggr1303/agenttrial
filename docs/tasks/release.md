# Release

## Confirmed
- The release tag is `v` + the version. The workflow stops unless the tag, the package version
  and `__version__` match.
- PyPI trusted publishing with the environment `pypi`, no API tokens.
- The wheel that is tested is the one that is published.
- The README installs from PyPI. [docs/ci.md](../ci.md) keeps the install from GitHub.
- The README is also the PyPI page, so its links to repo files are absolute.
- The sdist holds the package and the changelog, plus what Hatchling always adds.

## Rejected
- Packing the whole repo in the sdist: it would publish agent settings and tests nobody needs
  to install the package.

## Next
The human:
1. Adds the pending trusted publisher on PyPI: project `agenttrial-ai`, owner `AnshAggr1303`,
   repository `agenttrial`, workflow `release.yml`, environment `pypi`.
2. Publishes a GitHub release with the tag `v0.1.0a1`, marked as a pre-release.
