import json
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agenttrial.format import Conversation, Outcome, Turn
from agenttrial.runner.models import RunResults, TestRuns
from agenttrial.runner.store import RunStore, load_results

# 14:02 UTC, written in another time zone.
STARTED = datetime(2026, 12, 25, 19, 32, tzinfo=timezone(timedelta(hours=5.5)))


def make_store(runs_dir: Path, old: str = "v1", new: str = "v2", *test_ids: str) -> RunStore:
    return RunStore(
        runs_dir,
        started_at=STARTED,
        old_version=old,
        new_version=new,
        test_ids=test_ids or ("refund",),
    )


def conversation(version: str, test_id: str, run_index: int, text: str = "ok") -> Conversation:
    return Conversation(
        id=f"{version}-{test_id}-{run_index}",
        agent_version=version,
        test_id=test_id,
        run_index=run_index,
        turns=[Turn(role="agent", text=text)],
        outcome=Outcome(ended_by="agent"),
    )


def save(store: RunStore, old: str, new: str, *test_ids: str) -> RunResults:
    """One run per version of the first test; the other tests never ran."""
    tests = {test_id: TestRuns(test_id=test_id, old=[], new=[]) for test_id in test_ids}
    first = tests[test_ids[0]]
    # A gap in the indexes, as in a partial run.
    first.old = [conversation(old, test_ids[0], 0), conversation(old, test_ids[0], 2)]
    first.new = [conversation(new, test_ids[0], 0, "पैसा 🙃")]
    for item in (*first.old, *first.new):
        store.save_conversation(item)
    results = RunResults(
        run_id=store.run_id,
        started_at=STARTED,
        finished_at=STARTED,
        old_version=old,
        new_version=new,
        tests=tests,
        total_cost_usd=0.1 + 0.2,
        stopped_reason="cancelled",
    )
    store.save_results(results)
    return results


def test_round_trip_and_layout(tmp_path: Path):
    store = make_store(tmp_path, "v1", "v2", "z_test", "a-test")
    results = save(store, "v1", "v2", "z_test", "a-test")
    loaded = load_results(str(store.path))
    assert loaded == results
    assert list(loaded.tests) == ["z_test", "a-test"]
    assert {p.relative_to(store.path).as_posix() for p in store.path.rglob("*.*")} == {
        "results.json",
        "v1/z_test/0.json",
        "v1/z_test/2.json",
        "v2/z_test/0.json",
    }
    assert "पैसा" not in (store.path / "results.json").read_text(encoding="utf-8")


def test_existing_directory_is_not_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    letters = iter("aaaaaaaabbbb")
    monkeypatch.setattr(secrets, "choice", lambda _: next(letters))
    assert make_store(tmp_path).run_id == "20261225-140200-aaaa"
    assert make_store(tmp_path).run_id == "20261225-140200-bbbb"


def test_runs_dir_that_is_a_file(tmp_path: Path):
    (tmp_path / "file").write_text("")
    with pytest.raises(OSError):
        make_store(tmp_path / "file")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("../../evil", "a/b"),
        ("..", "."),
        ("results.json", ".results.json.tmp"),
        ("CON", "nul.txt"),
        ("lpt1 .x", "trailing."),
        ("v" * 300, "line\nbreak"),
        ("V1", "v1"),
        ("caf\u00e9", "cafe\u0301"),
        ("v1", "v1 "),
    ],
)
def test_unsafe_and_clashing_versions(old: str, new: str, tmp_path: Path):
    store = make_store(tmp_path / "a" / "runs", old, new)
    results = save(store, old, new, "refund")
    assert load_results(store.path) == results
    names = [p.name for p in store.path.iterdir() if p.is_dir()]
    assert len({name.lower() for name in names}) == 2
    assert all(name.isascii() and len(name) < 100 for name in names)
    assert set(names) != {old, new}  # at least one of the two had to change
    assert [p.name for p in tmp_path.iterdir()] == ["a"]
    assert [p.name for p in store.path.parent.iterdir()] == [store.run_id]


def test_a_version_spelt_like_a_made_up_name(tmp_path: Path):
    first = make_store(tmp_path, "a/b", "v2")
    save(first, "a/b", "v2", "refund")
    [made_up] = [p.name for p in first.path.iterdir() if p.name.startswith("a_b-")]

    second = make_store(tmp_path, "a/b", made_up)
    results = save(second, "a/b", made_up, "refund")
    assert load_results(second.path) == results


@pytest.mark.parametrize(
    "item",
    [
        conversation("v3", "refund", 0),
        conversation("v1", "other", 0),
        conversation("v1", "refund", 0).model_copy(update={"run_index": None}),
    ],
)
def test_conversation_of_another_suite_is_refused(item: Conversation, tmp_path: Path):
    with pytest.raises(ValueError, match="not a run of this suite"):
        make_store(tmp_path).save_conversation(item)


@pytest.mark.parametrize(
    "change",
    [{"agent_version": "v2"}, {"test_id": "other"}, {"run_index": 2}, {"surprise": "SECRET"}],
)
def test_wrong_or_damaged_conversation(change: dict[str, object], tmp_path: Path):
    store = make_store(tmp_path)
    save(store, "v1", "v2", "refund")
    path = store.path / "v1" / "refund" / "0.json"
    data = json.loads(path.read_bytes())
    data["turns"][0]["text"] = "SECRET"
    path.write_text(json.dumps({**data, **change}), encoding="utf-8")

    with pytest.raises(ValueError) as caught:
        load_results(store.path)
    message = str(caught.value)
    assert "'v1'" in message and "'refund'" in message and "0.json" in message
    assert "SECRET" not in message
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.parametrize("name", ["results.json", "v2/refund/0.json"])
def test_missing_file(name: str, tmp_path: Path):
    store = make_store(tmp_path)
    save(store, "v1", "v2", "refund")
    (store.path / name).unlink()
    with pytest.raises(ValueError, match=Path(name).name):
        load_results(store.path)


@pytest.mark.parametrize("version", ["../outside", "/etc", "a\x00b"])
def test_tampered_results_stay_inside(version: str, tmp_path: Path):
    store = make_store(tmp_path / "runs")
    save(store, "v1", "v2", "refund")
    path = store.path / "results.json"
    data = json.loads(path.read_bytes())
    path.write_text(json.dumps({**data, "old_version": version}), encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        load_results(store.path)
    # The file it looked for is below the run directory.
    assert f"{store.path}/" in str(caught.value).replace("\\\\", "/")
    assert ".." not in str(caught.value).split(str(store.path))[1]


def test_a_repeated_run_is_never_written(tmp_path: Path):
    store = make_store(tmp_path)
    results = save(store, "v1", "v2", "refund")
    written = (store.path / "results.json").read_bytes()
    results.tests["refund"].new *= 2
    with pytest.raises(ValueError, match="repeated"):
        store.save_results(results)
    assert (store.path / "results.json").read_bytes() == written
