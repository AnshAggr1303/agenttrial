"""The command's side of the two processes: start them, ask for runs, end them (ADR-0003).

POSIX process groups hold each version's subprocesses. On Windows only the process
itself is killed, and none of this has been tried there.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

from agenttrial.cli import protocol
from agenttrial.cli.agents import Reference
from agenttrial.cli.text import CliError, learn_keys, redact
from agenttrial.format import Conversation
from agenttrial.runner.runner import Version

SIDES = ("old", "new")
# A file that never returns while loading must not hang a CI job (ADR-0003).
_LOAD_S = 300
# How long agents and exit hooks get to finish, at the end and after Ctrl+C.
_GRACE_S = 4
# Silence this much longer than a run may take means a blocked event loop.
_SILENCE_S = 10
_WATCH_S = 0.5

# A session of its own: Ctrl+C in a terminal reaches only the command, and the
# group can be killed with everything that the agent started.
_OWN_GROUP: dict[str, Any] = (
    {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    if sys.platform == "win32"
    else {"start_new_session": True}
)


def _how(code: int) -> str:
    if code >= 0:
        return f"ended with exit code {code}"
    try:
        return f"was killed by {signal.Signals(-code).name}"
    except ValueError:
        return f"was killed by signal {-code}"


class _Process:
    """One child and the three threads that write to it, read from it and wait for it."""

    def __init__(
        self,
        side: str,
        directory: Path,
        on_message: Callable[[_Process, dict[str, Any]], None],
        on_end: Callable[[_Process, int], None],
    ) -> None:
        self.side = side
        self.version = ""
        self.modules: list[tuple[str, str, bool]] = []
        self.done = False  # it has said goodbye
        self.heard = time.monotonic()
        self.runs: dict[int, tuple[asyncio.Future[str], float]] = {}
        self._loop = asyncio.get_running_loop()
        self.ready: asyncio.Future[None] = self._loop.create_future()
        self.ended = asyncio.Event()
        self._on_message = on_message
        self._on_end = on_end
        self._outbox: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._popen = subprocess.Popen(
            [sys.executable, "-P", "-m", "agenttrial.cli.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=directory,
            **_OWN_GROUP,
        )
        reader = threading.Thread(target=self._read, daemon=True)
        for thread in (reader, threading.Thread(target=self._write, daemon=True)):
            thread.start()
        threading.Thread(target=self._wait, args=(reader,), daemon=True).start()

    def send(self, message: dict[str, Any]) -> None:
        # Never written here: a child that doesn't read must not stall the command.
        self._outbox.put(protocol.pack(message))

    def kill(self) -> None:
        if self._popen.returncode is None:
            self._kill_group()

    def _kill_group(self) -> None:
        if sys.platform == "win32":
            self._popen.kill()
            return
        # Only ever the group that `_OWN_GROUP` made: its id is the child's.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self._popen.pid, signal.SIGKILL)

    def _post(self, callback: Callable[..., None], *args: Any) -> None:
        with contextlib.suppress(RuntimeError):  # the loop is closed
            self._loop.call_soon_threadsafe(callback, *args)

    def _read(self) -> None:
        assert self._popen.stdout is not None
        try:
            while (message := protocol.receive(self._popen.stdout.fileno())) is not None:
                self.heard = time.monotonic()
                if message["type"] != "alive":
                    self._post(self._on_message, self, message)
        except (OSError, ValueError):
            self.kill()
        self._popen.stdout.close()

    def _write(self) -> None:
        stdin = self._popen.stdin
        assert stdin is not None
        # Closed only once the child has ended: to it, EOF means that we are gone.
        while (data := self._outbox.get()) is not None:
            with contextlib.suppress(OSError):
                protocol.write(stdin.fileno(), data)
        with contextlib.suppress(OSError):
            stdin.close()

    def _wait(self, reader: threading.Thread) -> None:
        code = self._popen.wait()
        # What the agent left running goes too. The group keeps its id while it has members.
        self._kill_group()
        reader.join(1)  # what it sent last comes before the news that it ended
        self._outbox.put(None)
        self._post(self._ended, code)

    def _ended(self, code: int) -> None:
        self.ended.set()
        self._on_end(self, code)


class Versions:
    """The old and the new version, each in its own process.

    The first thing that goes wrong fails every run that is waiting, so that both stop.
    After `cancel` nothing counts as going wrong: Ctrl+C wins.
    """

    def __init__(
        self,
        references: tuple[Reference, Reference],
        directories: tuple[Path, Path],
        *,
        concurrency: int,
        run_timeout_s: float,
    ) -> None:
        self._references = references
        self._directories = directories
        self._concurrency = concurrency
        self._run_timeout_s = run_timeout_s
        self._processes: list[_Process] = []
        self._failure: CliError | None = None
        self._deadline: float | None = None  # set by Ctrl+C
        self._next_id = 0
        self._watch: asyncio.Task[None] | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._watch is not None:
            self._watch.cancel()
        self.kill()
        await self._wait_for_end(1)

    async def load(self) -> None:
        """Start both and wait until both have their agent."""
        for side, reference, directory in zip(
            SIDES, self._references, self._directories, strict=True
        ):
            process = _Process(side, directory, self._message, self._end)
            self._processes.append(process)
            process.send(
                {
                    "type": "load",
                    "reference": list(reference),
                    "concurrency": self._concurrency,
                    "run_timeout_s": self._run_timeout_s,
                }
            )
        self._watch = asyncio.create_task(self._watchdog())
        await asyncio.gather(*(process.ready for process in self._processes))

    @property
    def modules(self) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str, bool]]]:
        """What each had imported when it last said so."""
        old, new = self._processes
        return old.modules, new.modules

    def version(self, side: int) -> Version:
        """The runner's view: a version whose runs are made by its process."""
        process = self._processes[side]

        async def make(
            messages: list[dict[str, Any]], test_id: str, run_index: int
        ) -> Conversation:
            if self._failure is not None:
                raise self._failure
            if self._deadline is not None:
                raise asyncio.CancelledError
            self._next_id += 1
            number = self._next_id
            answer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            process.runs[number] = answer, time.monotonic()
            process.send(
                {
                    "type": "run",
                    "id": number,
                    "messages": messages,
                    "test_id": test_id,
                    "run_index": run_index,
                }
            )
            try:
                conversation = Conversation.from_json(await answer)
            finally:
                del process.runs[number]
            return conversation.model_copy(update={"agent_version": name})

        # Once both are loaded, also without the keys that only the other one knows:
        # the name is saved, as a folder too.
        name = redact(process.version)
        return Version(name, make)

    def cancel(self) -> None:
        """Ctrl+C: the processes cancel their runs, and have a moment to clean up."""
        if self._deadline is None:
            self._deadline = time.monotonic() + _GRACE_S
            for process in self._processes:
                process.send({"type": "cancel"})

    def kill(self) -> None:
        """At once, both with their subprocesses. Safe to call from a signal handler."""
        for process in self._processes:
            process.kill()

    async def close(self) -> None:
        """Ask both to end, so that exit hooks run, and kill what takes too long."""
        for process in self._processes:
            process.send({"type": "bye"})
        deadline = self._deadline or time.monotonic() + _GRACE_S
        await self._wait_for_end(max(deadline - time.monotonic(), 0))
        self.kill()
        await self._wait_for_end(1)
        if self._deadline is not None:
            return
        if self._failure is not None:
            raise self._failure
        for process in self._processes:
            if not process.done:  # its late imports are unknown, so there is no verdict
                raise CliError(f"the process of the {process.side} version did not finish")

    async def _wait_for_end(self, timeout: float) -> None:
        waiting = [asyncio.create_task(process.ended.wait()) for process in self._processes]
        if waiting:
            _, late = await asyncio.wait(waiting, timeout=timeout)
            for task in late:
                task.cancel()

    def _check_loading(self) -> None:
        late = [process.side for process in self._processes if not process.ready.done()]
        if not late:
            return
        which = f"{' and '.join(late)} version{'s' if len(late) > 1 else ''}"
        # Failing ends `load`; leaving the context then kills both with their subprocesses.
        self._fail(f"loading the {which} did not finish within {_LOAD_S:g} s")

    async def _watchdog(self) -> None:
        limit = self._run_timeout_s + _SILENCE_S
        load_deadline = time.monotonic() + _LOAD_S
        while True:
            await asyncio.sleep(_WATCH_S)
            if time.monotonic() > load_deadline:
                self._check_loading()
            for process in self._processes:
                if not process.runs or self._deadline is not None:
                    continue
                since = max(process.heard, min(started for _, started in process.runs.values()))
                if time.monotonic() - since > limit:
                    self._fail(
                        f"the process of the {process.side} version stopped responding for "
                        f"{limit:g} s (is its event loop blocked?) and was killed"
                    )
                    process.kill()

    def _message(self, process: _Process, message: dict[str, Any]) -> None:
        # First, and out of the message: whatever follows may save or print.
        learn_keys(message.pop("keys", ()))
        kind = message["type"]
        if kind == "ready":
            process.version, process.modules = message["version"], message["modules"]
            if not process.ready.done():
                process.ready.set_result(None)
        elif kind == "result":
            waiting = process.runs.get(message["id"])
            if waiting is not None and not waiting[0].done():
                waiting[0].set_result(message["conversation"])
        elif kind == "done":
            process.modules, process.done = message["modules"], True
        elif kind == "error":
            if process.ready.done() and not process.ready.cancelled():
                self._fail(f"the process of the {process.side} version failed {message['error']}")
            else:
                self._fail(message["error"])  # names the reference itself

    def _end(self, process: _Process, code: int) -> None:
        if process.done:
            return
        loaded = process.ready.done() and not process.ready.cancelled()
        when = "during the runs" if loaded else "while loading"
        self._fail(f"the process of the {process.side} version {_how(code)} {when}")

    def _fail(self, message: str) -> None:
        if self._failure is not None or self._deadline is not None:
            return
        self._failure = CliError(message)
        for process in self._processes:
            for future in (process.ready, *(answer for answer, _ in process.runs.values())):
                if not future.done():
                    future.set_exception(self._failure)
                    future.exception()  # or asyncio reports that nobody retrieved it
