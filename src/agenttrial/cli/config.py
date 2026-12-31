"""The settings of a run: defaults, then agenttrial.yaml, then flags."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agenttrial.cli.text import CliError
from agenttrial.suite.loader import read_yaml
from agenttrial.verdict.models import Correction, Label

DEFAULT_CONFIG = "agenttrial.yaml"
_FLAGS = {"max_cost_usd": "--max-cost", "run_timeout_s": "--timeout"}


class Settings(BaseModel):
    """Every key agenttrial.yaml may set, with the ranges of run_suite() and decide()."""

    # Strict, like the suite: "5" or true in a file is a mistake, not a number.
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    suite: str = "tests.yaml"
    old: str | None = None
    new: str | None = None
    old_dir: str | None = None  # where that version starts
    new_dir: str | None = None
    runs: int | None = Field(default=None, ge=1, le=1000)
    concurrency: int = Field(default=5, ge=1)
    max_cost_usd: float | None = Field(default=None, ge=0)
    run_timeout_s: float = Field(default=120, gt=0)
    judge: str | None = None
    confidence: float = Field(default=0.95, gt=0, lt=1)
    margin: float = Field(default=0.2, gt=0, le=1)
    correction: Correction = "bonferroni"
    k: int = Field(default=5, ge=1)
    fail_on: list[Label] = Field(default_factory=lambda: ["REGRESSION", "INSUFFICIENT_DATA"])
    out_dir: str = ".agenttrial/runs"


def is_file(reference: str) -> bool:
    """True for `path/to/file.py:attr`, False for `package.module:attr`."""
    path = reference.rpartition(":")[0] or reference
    return path.endswith(".py") or "/" in path or os.sep in path


def load_settings(config: str | None, flags: dict[str, Any]) -> tuple[Settings, dict[str, Path]]:
    """The settings, and for `old` and `new` the directory their module names start at.

    Paths are relative to where they are written: the config file's directory, or
    the current one for a flag. `flags` holds only the flags that were given.
    """
    written: dict[str, Any] = {}
    base = Path(".")
    if config is None and os.path.exists(DEFAULT_CONFIG):
        config = DEFAULT_CONFIG
    if config is not None:
        name, data = read_yaml(config)
        if data is not None and not isinstance(data, dict):
            raise CliError(f"{name}: top level must be a mapping of settings")
        written = _checked(data or {}, name).model_dump(exclude_unset=True)
        base = Path(config).parent
    given = _checked(flags, None).model_dump(exclude_unset=True)

    bases = {side: Path(".") if side in given else base for side in ("old", "new")}
    for key, value in written.items():
        is_path = key in ("suite", "out_dir", "old_dir", "new_dir") or (
            key in ("old", "new") and is_file(str(value))
        )
        if is_path and value is not None and base != Path("."):
            written[key] = str(base / value)
    return Settings.model_validate({**written, **given}), bases


def _checked(data: dict[Any, Any], file: str | None) -> Settings:
    """Validate what one source says, so that the message can name it."""
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        lines = []
        for error in exc.errors():
            field = str(error["loc"][0]) if error["loc"] else "settings"
            if file is None:
                where = _FLAGS.get(field, "--" + field.replace("_", "-"))
            else:
                where = f"{file}: {field}"
            unknown = error["type"] == "extra_forbidden"
            lines.append(f"{where}: {'unknown key' if unknown else error['msg']}")
        raise CliError("; ".join(lines)) from None
