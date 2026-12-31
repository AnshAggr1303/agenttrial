"""The process of one version: it loads one agent and makes the runs it is given.

Started as `python -P -m agenttrial.cli.worker` in a session of its own (ADR-0003).
Everything it sends is redacted here, because only this process knows keys that the
agent loaded or set.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import signal
import sys
import threading
from typing import Any, NoReturn

from agenttrial.adapters.recorder import clean_text
from agenttrial.adapters.sdk import AgentRun
from agenttrial.cli import protocol
from agenttrial.cli.agents import Reference, load_agent
from agenttrial.cli.text import CliError, redact, redact_data, remember_keys
from agenttrial.format import Conversation
from agenttrial.runner.runner import Threads, make_run

_BEAT_S = 1


class _Channel:
    """The pipes to the command, moved out of the agent's reach."""

    def __init__(self) -> None:
        # Copies are not inherited by subprocesses. Then descriptor 0 gives EOF and
        # descriptor 1 is stderr, so nothing the agent does can touch the protocol.
        self._in, self._out = os.dup(0), os.dup(1)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.setmode(self._in, os.O_BINARY)
            msvcrt.setmode(self._out, os.O_BINARY)
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
        os.dup2(2, 1)
        # It still buffers as for a pipe: a crash would lose what the agent printed.
        with contextlib.suppress(AttributeError, OSError, ValueError):
            sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
        self._lock = threading.Lock()
        self.inbox: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        # A thread of its own: a blocked event loop must not hide that the command is gone.
        try:
            while (message := protocol.receive(self._in)) is not None:
                self.inbox.put(message)
        finally:
            _end_all()

    def send(self, message: dict[str, Any]) -> None:
        data = protocol.pack(message)
        with self._lock, contextlib.suppress(OSError):  # gone: `_listen` sees that
            protocol.write(self._out, data)


def _end_all() -> None:
    """Without the command: end this process and everything the agent started."""
    # Only a group that this process leads. Any other may hold the user's shell.
    if sys.platform != "win32" and os.getpgrp() == os.getpid():
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(1)


def _modules(before: set[str]) -> list[tuple[str, str, bool]]:
    """Name and file of every module, and whether the agent brought it in."""
    found = []
    for name, module in list(sys.modules.items()):
        try:
            file = getattr(module, "__file__", None)
        except Exception:
            continue
        if isinstance(file, str):
            added = name.partition(".")[0] not in before
            found.append((name, redact(os.path.realpath(file)), added))
    return found


def _redacted(conversation: Conversation) -> str:
    """As JSON, without keys in anything that the agent wrote."""
    remember_keys()
    data = conversation.model_dump()
    for turn in data["turns"]:
        turn["text"] = redact(turn["text"])
        turn["tool_calls"] = redact_data(turn["tool_calls"])
    data["outcome"]["error"] = redact_data(data["outcome"]["error"])
    return Conversation.model_validate(data).to_json()


def _describe(exc: BaseException) -> str:
    try:
        return f"{type(exc).__name__}: {exc}"
    except Exception:
        return type(exc).__name__


async def _beat(channel: _Channel) -> None:
    while True:
        channel.send({"type": "alive"})
        await asyncio.sleep(_BEAT_S)


async def _serve(channel: _Channel, agent: AgentRun, job: dict[str, Any], before: set[str]) -> None:
    loop = asyncio.get_running_loop()
    messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def forward() -> None:
        with contextlib.suppress(RuntimeError):  # the loop is closed
            while True:
                loop.call_soon_threadsafe(messages.put_nowait, channel.inbox.get())

    threading.Thread(target=forward, daemon=True).start()
    beat = asyncio.create_task(_beat(channel))
    threads = Threads(job["concurrency"])
    running: set[asyncio.Task[None]] = set()

    async def run(order: dict[str, Any]) -> None:
        try:
            conversation = await make_run(
                agent,
                order["messages"],
                order["test_id"],
                order["run_index"],
                timeout_s=job["run_timeout_s"],
                threads=threads,
            )
            result = _redacted(conversation)
            channel.send({"type": "result", "id": order["id"], "conversation": result})
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # ours, not the agent's: also SystemExit in a run
            remember_keys()
            channel.send({"type": "error", "error": redact(f"in a run: {_describe(exc)}")})

    while (message := await messages.get())["type"] != "bye":
        if message["type"] == "run":
            task = asyncio.create_task(run(message))
            running.add(task)
            task.add_done_callback(running.discard)
        elif message["type"] == "cancel":
            for task in running:
                task.cancel()
    if running:
        await asyncio.wait(running)
    threads.close()
    remember_keys()
    channel.send({"type": "done", "modules": _modules(before)})
    beat.cancel()


def _fail(channel: _Channel, error: str) -> NoReturn:
    remember_keys()
    channel.send({"type": "error", "error": redact(error)})
    with contextlib.suppress(Exception):
        sys.stdout.flush()
    os._exit(1)  # no exit hooks, and no waiting for the agent's threads


def main() -> None:
    channel = _Channel()
    job = channel.inbox.get()
    remember_keys()
    before = {name.partition(".")[0] for name in sys.modules}
    try:
        # Outside any event loop: an agent file may run one of its own.
        agent = load_agent(Reference(*job["reference"]))
        version = redact(clean_text(agent.version))
        channel.send({"type": "ready", "version": version, "modules": _modules(before)})
    except CliError as exc:
        _fail(channel, str(exc))
    except BaseException as exc:
        _fail(channel, f"{job['reference'][0]}: cannot import: {_describe(exc)}")
    try:
        asyncio.run(_serve(channel, agent, job, before))
    except BaseException as exc:  # e.g. SystemExit in a task of the agent
        _fail(channel, f"in a run: {_describe(exc)}")
    # Returning lets exit hooks run, say a trace upload. The command kills us if they hang.


if __name__ == "__main__":
    main()
