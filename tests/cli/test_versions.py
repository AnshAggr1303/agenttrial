"""The processes of the two versions, where the acceptance tests don't reach."""

import asyncio
import sys
from pathlib import Path

import pytest

from agenttrial.cli.agents import parse_reference
from agenttrial.cli.text import CliError
from agenttrial.cli.versions import Versions

AGENTS = """\
import asyncio, os

import agenttrial

@agenttrial.agent(version="one")
async def old(messages):
    await asyncio.sleep(60)

@agenttrial.agent(version="two")
async def new(messages):
    os._exit(7)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="not tried on Windows")
async def test_one_death_fails_the_runs_of_both(tmp_path: Path):
    """The other version's run must not be waited for."""
    (tmp_path / "atx_agents.py").write_text(AGENTS)
    references = (
        parse_reference(f"{tmp_path}/atx_agents.py:old", tmp_path),
        parse_reference(f"{tmp_path}/atx_agents.py:new", tmp_path),
    )
    async with Versions(references, (tmp_path, tmp_path), concurrency=2, run_timeout_s=60) as both:
        await both.load()
        runs = [
            both.version(side).make([{"role": "user", "text": "hi"}], "t", 0) for side in (0, 1)
        ]
        ended = await asyncio.wait_for(asyncio.gather(*runs, return_exceptions=True), 20)
    assert [type(exc) for exc in ended] == [CliError, CliError]
    assert "new version ended with exit code 7" in str(ended[0])
