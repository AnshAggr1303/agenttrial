"""The commands. Exit codes: 0 fine, 1 a label in fail_on, 2 we failed, 130 interrupted."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, NoReturn, TextIO

import typer

import agenttrial
from agenttrial.cli.config import load_settings
from agenttrial.cli.init import write_starters
from agenttrial.cli.render import print_report
from agenttrial.cli.report import Report, load_report, to_json
from agenttrial.cli.run import execute, prepare
from agenttrial.cli.text import CliError, clean, forgetting_keys, redact
from agenttrial.suite import SuiteError

_IDENTICAL = (
    "warning: old and new behaved identically in every run. Check they really differ "
    "(shared settings or imports?)"
)


def _fill_standard_descriptors() -> None:
    """Point the descriptors that were closed at start, as with `2>&-`, at the null device."""
    # Else the next files and pipes get their numbers, and pass for stdin, stdout or stderr.
    for descriptor in (0, 1, 2):
        try:
            os.fstat(descriptor)
        except OSError:
            os.open(os.devnull, os.O_RDWR)  # gets the lowest free number: this one
            os.set_inheritable(descriptor, True)  # the versions' processes need them too
    # None would make `print(file=sys.stderr)` write to stdout, among the report.
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", errors="backslashreplace")  # noqa: SIM115


# First thing: before anything is opened, and before a usage error is printed.
_fill_standard_descriptors()

app = typer.Typer(
    add_completion=False,
    # Pretty tracebacks print local variables, and with them API keys.
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    help="Run an agent many times, old against new, and say what got worse.",
)


def _exit_with(body: Callable[[], int]) -> NoReturn:
    """Run a command. Any failure of ours is 2: Python's 1 would look like a regression."""
    with forgetting_keys():
        try:
            code = body()
            if sys.stdout is not None:  # None if it was closed from the start
                sys.stdout.flush()  # here, where a closed pipe is still ours to handle
        except (CliError, SuiteError) as exc:
            code = _fail(str(exc))
        except KeyboardInterrupt:
            typer.echo("interrupted", err=True)
            code = 130
        except BaseException as exc:
            # A closed stdout, as in `agenttrial run | true`. rich makes it a SystemExit.
            if isinstance(exc, BrokenPipeError) or isinstance(exc.__context__, BrokenPipeError):
                _discard_stdout()
                code = 2
            else:
                code = _fail(f"{type(exc).__name__}: {exc}", one_line=True)
    raise typer.Exit(code)


def _discard_stdout() -> None:
    """Nobody reads it: keep Python's flush at exit from complaining."""
    with contextlib.suppress(OSError, ValueError):
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)


def _fail(message: str, *, one_line: bool = False) -> int:
    message = redact(message)  # before splitting: a key may hold a line break
    # Only the suite's messages have lines of their own.
    lines = message.split("\n") if not one_line and "\n  " in message else [message]
    typer.echo("error: " + "\n".join(clean(line, 2000) for line in lines), err=True)
    return 2


def _show(
    report: Report,
    *,
    details: bool,
    json_to: str | None,
    json_file: Path | None,
    stdout: TextIO,
) -> None:
    if json_to == "-":
        print(to_json(report), file=stdout)
    else:
        # Written first: a failure here must not follow a printed "exit 0" or "exit 1".
        if json_file is not None:
            json_file.write_text(to_json(report) + "\n", encoding="utf-8")
        print_report(report, details=details)
    if report.identical_behavior:
        typer.echo(_IDENTICAL, err=True)


def _version(wanted: bool) -> None:
    if wanted:
        typer.echo(f"agenttrial {agenttrial.__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    pass


Json = Annotated[
    str | None, typer.Option("--json", metavar="PATH", help="Write the report, '-' for stdout.")
]
Details = Annotated[bool, typer.Option("--details", help="Say why, and what changed.")]


@app.command()
def run(
    old: Annotated[str | None, typer.Option(help="file.py:attr or module:attr")] = None,
    new: Annotated[str | None, typer.Option(help="file.py:attr or module:attr")] = None,
    suite: Annotated[str | None, typer.Option(help="Default: tests.yaml")] = None,
    config: Annotated[str | None, typer.Option(help="Default: agenttrial.yaml, if any")] = None,
    runs: Annotated[int | None, typer.Option(help="Per version, for every test.")] = None,
    concurrency: Annotated[int | None, typer.Option(help="Runs at once.")] = None,
    max_cost: Annotated[float | None, typer.Option(help="Stop above this cost in USD.")] = None,
    timeout: Annotated[float | None, typer.Option(help="Seconds per run.")] = None,
    judge: Annotated[str | None, typer.Option(help="anthropic:<model>")] = None,
    confidence: Annotated[float | None, typer.Option(help="Default: 0.95")] = None,
    margin: Annotated[float | None, typer.Option(help="Smallest drop that matters.")] = None,
    fail_on: Annotated[
        list[str] | None,
        typer.Option(help="Label that fails, repeatable. Default: REGRESSION, INSUFFICIENT_DATA."),
    ] = None,
    out_dir: Annotated[str | None, typer.Option(help="Where runs are saved.")] = None,
    old_dir: Annotated[
        str | None, typer.Option(help="Where the old version starts. Default: its project.")
    ] = None,
    new_dir: Annotated[str | None, typer.Option(help="The same for the new one.")] = None,
    json_to: Json = None,
    details: Details = False,
    quiet: Annotated[bool, typer.Option("--quiet", help="No progress bar.")] = False,
) -> None:
    """Run the suite on the old and the new agent and give a verdict per test."""
    flags: dict[str, Any] = {
        "old": old,
        "new": new,
        "suite": suite,
        "runs": runs,
        "concurrency": concurrency,
        "max_cost_usd": max_cost,
        "run_timeout_s": timeout,
        "judge": judge,
        "confidence": confidence,
        "margin": margin,
        "fail_on": fail_on or None,
        "out_dir": out_dir,
        "old_dir": old_dir,
        "new_dir": new_dir,
    }

    def body() -> int:
        given = {name: value for name, value in flags.items() if value is not None}
        settings, bases = load_settings(config, given)
        json_file = None if json_to in (None, "-") else Path(json_to)

        def finish(report: Report) -> None:
            _show(report, details=details, json_to=json_to, json_file=json_file, stdout=sys.stdout)

        return execute(prepare(settings, bases), quiet=quiet, finish=finish)

    _exit_with(body)


@app.command()
def report(
    run_dir: Annotated[str, typer.Argument(help="The directory of a saved run.")],
    json_to: Json = None,
    details: Details = False,
) -> None:
    """Show a saved run again, without running anything."""

    def body() -> int:
        loaded = load_report(run_dir)
        json_file = None if json_to in (None, "-") else Path(json_to)
        _show(loaded, details=details, json_to=json_to, json_file=json_file, stdout=sys.stdout)
        return loaded.exit_code

    _exit_with(body)


@app.command()
def init() -> None:
    """Create a starter tests.yaml and agenttrial.yaml."""

    def body() -> int:
        for line in write_starters():
            typer.echo(line)
        return 0

    _exit_with(body)
