"""Print a report: the table, the details and the footer.

Everything that comes from the report goes through `Keys.clean`, and only as rich `Text`,
so that a tool name can't break a line or be read as markup.
"""

from __future__ import annotations

import sys
from decimal import Decimal

from rich.console import Console
from rich.table import Table
from rich.text import Text

from agenttrial.cli.report import Report, TestReport, is_own_reason
from agenttrial.cli.text import Keys

_STYLES = {
    "REGRESSION": "bold red",
    "IMPROVEMENT": "bold green",
    "NO_CHANGE": "green",
    "RUN_MORE": "yellow",
    "INSUFFICIENT_DATA": "magenta",
}
_COUNT_ORDER = ("REGRESSION", "IMPROVEMENT", "RUN_MORE", "INSUFFICIENT_DATA", "NO_CHANGE")
_NOTABLE = 3
# So wide that nothing is wrapped or cut in a file or a pipe.
_UNLIMITED = 100_000


def print_report(report: Report, *, details: bool) -> None:
    if sys.stdout is None:  # closed, as with `>&-`: the exit code still tells
        return
    terminal = sys.stdout.isatty()
    console = Console(
        file=sys.stdout,
        force_terminal=terminal,
        width=None if terminal else _UNLIMITED,
        markup=False,
        emoji=False,
        highlight=False,
    )

    def line(text: str = "") -> None:
        console.print(Text(text), soft_wrap=True)

    keys = Keys()  # once for the whole report
    console.print(_table(report, keys))
    if details:
        for test in report.tests:
            line()
            for index, text in enumerate(_details(test, report.settings.k, keys)):
                line(("    " if index else "  ") + text)
    line()
    for text in _footer(report, keys):
        line("  " + text)


def _table(report: Report, keys: Keys) -> Table:
    # Exact: 0.999 is "99.9%", never a rounded "100%".
    level = f"{Decimal(repr(report.settings.confidence)) * 100:f}".rstrip("0").rstrip(".")
    table = Table(box=None, padding=(0, 0, 0, 2), pad_edge=True, header_style=None)
    for title in ("test", "verdict", "old", "new", f"change ({level}% CI)", "path", "cost"):
        # On a narrow terminal fold, so that nothing is lost.
        table.add_column(Text(title), overflow="fold")
    for test in report.tests:
        verdict = test.verdict
        change = "n/a"
        if verdict.diff is not None and verdict.ci_low is not None and verdict.ci_high is not None:
            diff = "0" if verdict.diff == 0 else f"{verdict.diff * 100:+.0f}"
            change = f"{diff} pts ({verdict.ci_low * 100:+.0f}, {verdict.ci_high * 100:+.0f})"
        cells = (
            Text(keys.clean(test.test_id)),
            Text(verdict.label, style=_STYLES[verdict.label]),
            Text(f"{verdict.old.passes}/{verdict.old.valid_runs}"),
            Text(f"{verdict.new.passes}/{verdict.new.valid_runs}"),
            Text(change),
            Text(keys.clean(test.path.summary)),
            Text("n/a" if verdict.cost_change is None else f"{verdict.cost_change:+.0%}"),
        )
        table.add_row(*cells)
    return table


def _details(test: TestReport, k: int, keys: Keys) -> list[str]:
    old, new = (
        "n/a" if side.pass_at_k is None else f"{side.pass_at_k:.0%}"
        for side in (test.verdict.old, test.verdict.new)
    )
    lines = [
        keys.clean(test.test_id),
        keys.clean(test.verdict.reason, 1000),
        f"pass^{k}: old {old}, new {new}",
        *(keys.clean(note, 200) for note in test.path.notable[:_NOTABLE]),
    ]
    if len(test.path.notable) > _NOTABLE:
        lines.append(f"+{len(test.path.notable) - _NOTABLE} more")
    return lines


def _footer(report: Report, keys: Keys) -> list[str]:
    counts = " \u00b7 ".join(
        f"{report.counts[label]} {label.lower().replace('_', ' ')}"
        for label in _COUNT_ORDER
        if report.counts.get(label)
    )
    total = report.cost.total_usd
    cost = "n/a"
    if total is not None:
        cost = f"${total:.4f}" if 0 < total < 0.01 else f"${total:.2f}"
        cost += {"none": "", "partly": " (partly simulated)", "all": " (simulated)"}[
            report.cost.simulated
        ]
    lines = [f"{counts}    total cost {cost}"]

    for test in report.tests:
        sides = (("old", test.verdict.old.errors), ("new", test.verdict.new.errors))
        errors = ", ".join(f"{name} {number}" for name, number in sides if number)
        if errors:
            lines.append(f"errors in {keys.clean(test.test_id)}: {errors}")
    if report.interrupted:
        lines.append("interrupted: partial results, not every run was made or judged")
    elif report.stopped_reason == "budget":
        lines.append("stopped early: the budget (max cost) was reached before every run was made")
    if report.judge is None:
        lines.append("judge rubrics were not checked: no judge is configured (--judge)")
    lines.append(f"saved to {keys.clean(report.run_dir, None)}")
    reason = report.exit_reason
    if not is_own_reason(reason):  # cleaning would redact our words too
        reason = keys.clean(reason, 200)
    lines.append(f"exit {report.exit_code}: {reason}")
    return lines
