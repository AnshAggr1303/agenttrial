"""The one report of a run: what is saved, what `--json` writes and what gets printed."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

import agenttrial
from agenttrial.adapters.recorder import clean_text
from agenttrial.cli.config import Settings
from agenttrial.cli.text import CliError, Keys
from agenttrial.diff import PathDiff
from agenttrial.evals import RunScore, ScoreReport
from agenttrial.format import Conversation
from agenttrial.runner import RunResults
from agenttrial.runner.models import StoppedReason
from agenttrial.suite import TestSuite
from agenttrial.verdict import SuiteVerdict, TestVerdict
from agenttrial.verdict.models import Label

_FILE = "report.json"
Simulated = Literal["none", "partly", "all"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReportSettings(Settings):
    min_valid_runs: int  # the engine's: not for the user to change


class SideScores(_Model):
    passes: int
    fails: int
    errors: int
    failed_checks: dict[str, int]  # by check name, "judge" for the judge


class Scores(_Model):
    old: SideScores
    new: SideScores


class TestReport(_Model):
    test_id: str
    verdict: TestVerdict
    path: PathDiff
    scores: Scores


class Cost(_Model):
    total_usd: float | None  # None: no run reported a cost
    simulated: Simulated


class JudgeUsage(_Model):
    calls: int
    cache_hits: int


class Report(_Model):
    """See docs/json-report.md. No conversation text is in here."""

    schema_version: Literal[1]
    agenttrial_version: str
    run_id: str
    run_dir: str
    started_at: AwareDatetime
    finished_at: AwareDatetime
    old_version: str
    new_version: str
    interrupted: bool
    stopped_reason: StoppedReason | None
    settings: ReportSettings
    counts: dict[Label, int]
    tests: list[TestReport]
    identical_behavior: bool
    cost: Cost
    # None: tests have a judge rubric, but no judge was configured to check it.
    judge: JudgeUsage | None
    exit_code: Literal[0, 1, 130]
    exit_reason: str = Field(min_length=1)


def _side(scores: list[RunScore]) -> SideScores:
    statuses = Counter(score.status for score in scores)
    failed: Counter[str] = Counter()
    for score in scores:
        failed.update(check.name for check in score.checks if not check.passed)
        if score.judge is not None and not score.judge.passed:
            failed["judge"] += 1
    return SideScores(
        passes=statuses["pass"],
        fails=statuses["fail"],
        errors=statuses["error"],
        failed_checks=dict(failed),
    )


def identical_behavior(results: RunResults) -> bool:
    """Whether old and new did the same in every run number that is valid in both.

    False if there is no such run: then nothing is known.
    """
    compared = False
    for test in results.tests.values():
        old = {run.run_index: _behavior(run) for run in test.old if not run.errored}
        for run in test.new:
            if run.errored or run.run_index not in old:
                continue
            if _behavior(run) != old[run.run_index]:
                return False
            compared = True
    return compared


def _behavior(run: Conversation) -> str:
    """The replies, and the tools called with their arguments, in order."""
    turns = [turn for turn in run.turns if turn.role == "agent"]
    calls = [(call.name, call.args) for turn in turns for call in turn.tool_calls]
    # As JSON, so that 1, 1.0 and true differ, and the order of keys doesn't.
    return json.dumps([[turn.text for turn in turns], calls], sort_keys=True)


def _cost(results: RunResults) -> Cost:
    priced = [
        run.cost_simulated
        for test in results.tests.values()
        for run in (*test.old, *test.new)
        if run.cost_usd is not None
    ]
    if not priced:
        return Cost(total_usd=None, simulated="none")
    simulated: Simulated = "all" if all(priced) else "partly" if any(priced) else "none"
    return Cost(total_usd=results.total_cost_usd, simulated=simulated)


# Every `exit_reason` we write. `is_own_reason` knows them by the same words.
_INTERRUPTED = "interrupted"
_NOTHING_SET = "no label is set to fail"


def _found(labels: Sequence[str]) -> str:
    return f"{' and '.join(labels)} found"


def _none_found(labels: Sequence[str]) -> str:
    return f"no {' or '.join(labels)} found"


def _outcome(counts: dict[Label, int], fail_on: list[Label]) -> tuple[Literal[0, 1], str]:
    wanted = list(dict.fromkeys(fail_on))
    found = [label for label in wanted if counts[label]]
    if found:
        return 1, _found(found)
    if not wanted:
        return 0, _NOTHING_SET
    return 0, _none_found(wanted)


def is_own_reason(text: str) -> bool:
    """Whether all of an `exit_reason` is ours, so that a key which is one of its words stays.

    Asked of the text, as `agenttrial report` reads it from a file that anyone can edit.
    """
    if text in (_INTERRUPTED, _NOTHING_SET):
        return True
    labels = [word for word in text.split(" ") if word in get_args(Label)]
    once_each = 0 < len(labels) == len(set(labels))
    # Rebuilt from its labels: anything else in it, however small, makes it differ.
    return once_each and text in (_found(labels), _none_found(labels))


def build_report(
    *,
    suite: TestSuite,
    results: RunResults,
    scores: ScoreReport,
    verdict: SuiteVerdict,
    diffs: dict[str, PathDiff],
    settings: Settings,
    run_dir: str,
    judge_calls: int,
    interrupted: bool,
) -> Report:
    code, reason = _outcome(verdict.counts, settings.fail_on)
    unchecked = settings.judge is None and any(
        case.judge is not None and case.judge.strip() for case in suite.tests
    )
    judge = None if unchecked else JudgeUsage(calls=judge_calls, cache_hits=scores.judge_cache_hits)
    report = Report(
        schema_version=1,
        agenttrial_version=agenttrial.__version__,
        run_id=results.run_id,
        run_dir=run_dir,
        started_at=results.started_at,
        finished_at=results.finished_at,
        old_version=results.old_version,
        new_version=results.new_version,
        interrupted=interrupted,
        stopped_reason=results.stopped_reason,
        settings=ReportSettings.model_validate(
            {**settings.model_dump(), "min_valid_runs": verdict.min_valid_runs}
        ),
        counts=verdict.counts,
        tests=[
            TestReport(
                test_id=case.id,
                verdict=verdict.tests[case.id],
                path=diffs[case.id],
                scores=Scores(
                    old=_side(scores.tests[case.id].old), new=_side(scores.tests[case.id].new)
                ),
            )
            for case in suite.tests
        ],
        identical_behavior=identical_behavior(results),
        cost=_cost(results),
        judge=judge,
        exit_code=130 if interrupted else code,
        exit_reason=_INTERRUPTED if interrupted else reason,
    )
    return _redacted(report)


def _fixed(annotation: Any) -> bool:
    """Whether a field holds words of our own, like a label."""
    return get_origin(annotation) is Literal or any(map(_fixed, get_args(annotation)))


def _redacted(value: Any, keys: Keys | None = None) -> Any:
    """Without API keys, so that the files are as safe as the terminal.

    `keys.redact` on every text that isn't ours, also in fields that are added later.
    Ours, and kept as they are: field names, the keys of a mapping (labels, names of
    checks), the values of `Literal` fields and an `exit_reason` that is all our words.
    A key may be one of those words.
    """
    keys = keys or Keys()  # looked up once for the whole report
    if isinstance(value, BaseModel):
        update = {
            name: _redacted(getattr(value, name), keys)
            for name, field in type(value).model_fields.items()
            if not _fixed(field.annotation)
            and not (name == "exit_reason" and is_own_reason(getattr(value, name)))
        }
        return value.model_copy(update=update)
    if isinstance(value, str):
        return keys.redact(clean_text(value))
    if isinstance(value, list):
        return [_redacted(item, keys) for item in value]
    if isinstance(value, dict):
        return {key: _redacted(item, keys) for key, item in value.items()}
    return value


def to_json(report: Report) -> str:
    return report.model_dump_json(indent=2)


def save_report(report: Report, run_dir: Path) -> None:
    """Write report.json: all of it, or nothing."""
    handle, temporary = tempfile.mkstemp(dir=run_dir, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(to_json(report))
        os.replace(temporary, run_dir / _FILE)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_report(run_dir: str) -> Report:
    """The report of a saved run, which now is where the user says it is."""
    try:
        report = Report.model_validate_json((Path(run_dir) / _FILE).read_bytes())
    except OSError as exc:
        raise CliError(f"cannot read {_FILE} in {run_dir!r}: {exc.strerror or exc}") from None
    except ValueError:
        # Pydantic's message quotes the file.
        raise CliError(f"{_FILE} in {run_dir!r} is damaged or from another version") from None
    return _redacted(report.model_copy(update={"run_dir": run_dir}))
