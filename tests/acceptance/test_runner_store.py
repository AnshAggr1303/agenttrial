"""Acceptance tests for spec 004, rule 11: what `run_suite` saves, and `load_results`.

Test names say what they prove. The layout of results.json is not tested, only that
it is there and that damage to it is noticed.
"""

import asyncio
import json
import re
import time
import unicodedata
from collections.abc import Callable, Coroutine, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

import pytest

import agenttrial
from agenttrial import Conversation, RunResults, TestSuite, run_suite

# isort: split
# On its own, because ruff sorts it differently before the module exists.
from agenttrial.runner import load_results

TIMEOUT = 20  # only reached when something is stuck

Messages = list[dict[str, Any]]
T = TypeVar("T")


def make_suite(*test_ids: str, runs: int = 1) -> TestSuite:
    tests = [{"id": test_id, "input": f"input of {test_id}"} for test_id in test_ids]
    return TestSuite.model_validate({"suite": "s", "defaults": {"runs": runs}, "tests": tests})


def quick(version: str) -> Any:
    @agenttrial.agent(version=version)
    async def bot(messages: Messages) -> str:
        return f"reply to {messages[0]['text']}"

    return bot


async def limited(work: Coroutine[Any, Any, T]) -> T:
    """Await `work` in a task of its own, and fail instead of hanging."""
    task = asyncio.create_task(work)
    await asyncio.wait({task}, timeout=TIMEOUT)
    if not task.done():
        task.cancel()
        pytest.fail("run_suite is stuck")
    assert not task.cancelled(), "CancelledError escaped"
    return task.result()


async def until(condition: Callable[[], object]) -> None:
    """Wait for something that another task does."""
    end = time.monotonic() + TIMEOUT / 2
    while not condition():
        assert time.monotonic() < end, "waited too long"
        await asyncio.sleep(0.005)


async def simple_run(runs_dir: Path | str) -> RunResults:
    """Versions `old-bot` and `new-bot`, test `refund`, runs 0 and 1."""
    suite = make_suite("refund", runs=2)
    return await limited(
        run_suite(suite, old=quick("old-bot"), new=quick("new-bot"), runs_dir=runs_dir)
    )


def files_in(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


# Where the files are


async def test_paths_are_version_test_id_and_run_index(tmp_path: Path):
    results = await limited(
        run_suite(
            make_suite("refund_failed-1", "balance", runs=2),
            old=quick("v1"),
            new=quick("v2-shorter-prompt"),
            runs_dir=tmp_path,
        )
    )
    run_dir = tmp_path / results.run_id
    assert files_in(tmp_path) == {f"{results.run_id}/results.json"} | {
        f"{results.run_id}/{version}/{test_id}/{index}.json"
        for version in ("v1", "v2-shorter-prompt")
        for test_id in ("refund_failed-1", "balance")
        for index in (0, 1)
    }
    for test_id, runs in results.tests.items():
        for conv in (*runs.old, *runs.new):
            path = run_dir / conv.agent_version / test_id / f"{conv.run_index}.json"
            assert Conversation.from_json(path.read_bytes()) == conv
    assert isinstance(json.loads((run_dir / "results.json").read_bytes()), dict)


async def test_default_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    results = await limited(
        run_suite(make_suite("refund"), old=quick("old-bot"), new=quick("new-bot"))
    )
    run_dir = tmp_path / ".agenttrial" / "runs" / results.run_id
    assert files_in(tmp_path) == {
        (run_dir / name).relative_to(tmp_path).as_posix()
        for name in ("results.json", "old-bot/refund/0.json", "new-bot/refund/0.json")
    }
    assert load_results(run_dir) == results


@pytest.mark.parametrize("kind", [str, Path])
async def test_directories_can_be_str_or_path(kind: Callable[[Path], Any], tmp_path: Path):
    runs_dir = tmp_path / "not" / "there yet"
    results = await simple_run(kind(runs_dir))
    assert load_results(kind(runs_dir / results.run_id)) == results


async def test_conversations_are_written_when_they_end_and_results_json_last(tmp_path: Path):
    release = asyncio.Event()
    starts: list[int] = []

    @agenttrial.agent(version="old-bot")
    async def old(messages: Messages) -> str:
        starts.append(1)
        if len(starts) == 3:
            await release.wait()
        return "ok"

    task = asyncio.create_task(
        run_suite(
            make_suite("refund", runs=3),
            old=old,
            new=quick("new-bot"),
            concurrency=1,
            runs_dir=tmp_path,
        )
    )
    done = {f"{version}-bot/refund/{index}.json" for version in ("old", "new") for index in (0, 1)}
    try:
        await until(lambda: len(starts) == 3)
        [run_dir] = tmp_path.iterdir()
        await until(lambda: done <= files_in(run_dir))
        for name in done:
            assert Conversation.from_json((run_dir / name).read_bytes()).turns[-1].text
        assert not (run_dir / "results.json").exists()
        assert not (run_dir / "old-bot/refund/2.json").exists()
    finally:
        release.set()
    results = await limited(asyncio.wait_for(task, TIMEOUT))
    last = {"old-bot/refund/2.json", "new-bot/refund/2.json", "results.json"}
    assert files_in(run_dir) == done | last
    assert load_results(run_dir) == results


# The run id and the timestamps


@pytest.fixture
def far_from_utc(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Local time is 5.5 hours ahead of UTC."""
    if not hasattr(time, "tzset"):
        pytest.skip("this system can't change its time zone")
    with monkeypatch.context() as patch:
        patch.setenv("TZ", "XXX-5:30")
        time.tzset()
        yield
    time.tzset()


@pytest.mark.usefixtures("far_from_utc")
async def test_run_id_and_timestamps_are_in_utc(tmp_path: Path):
    before = datetime.now(UTC)
    results = await simple_run(tmp_path)
    after = datetime.now(UTC)

    # Date and time first, biggest unit first: this is why the ids sort by time.
    assert re.fullmatch(r"\d{8}-\d{6}-[A-Za-z0-9_-]{4}", results.run_id)
    stamp = datetime.strptime(results.run_id[:15], "%Y%m%d-%H%M%S").replace(tzinfo=UTC)
    assert before.replace(microsecond=0) <= stamp <= after
    assert results.started_at.utcoffset() == results.finished_at.utcoffset() == timedelta(0)
    assert before <= results.started_at <= results.finished_at <= after
    assert [path.name for path in tmp_path.iterdir()] == [results.run_id]


async def test_suites_started_together_do_not_share_a_directory(tmp_path: Path):
    async def together() -> list[RunResults]:
        return list(await asyncio.gather(*(simple_run(tmp_path) for _ in range(5))))

    found = await limited(together())
    assert {path.name for path in tmp_path.iterdir()} == {results.run_id for results in found}
    assert len({results.run_id for results in found}) == 5
    for results in found:
        assert load_results(tmp_path / results.run_id) == results


# Everything comes back exactly


async def test_round_trip_is_exact(tmp_path: Path):
    text = 'Rs ₹1500 — पैसा कट गया 🙃 \r\n\t"quoted" \\ \u2028 \x00 \x7f ü u\u0308'
    result = {
        "amount": 0.1 + 0.2,
        "tiny": 5e-324,
        "big": 10**30,
        "nested": [{"a": [None, True, {"ü": []}]}, -0.0, 1e22],
        "text": text,
    }

    @agenttrial.tool
    def status(txn_id: str, options: dict[str, Any]) -> dict[str, Any]:
        return result

    @agenttrial.tool
    def broken() -> None:
        raise ValueError(text)

    @agenttrial.agent(version="old-bot")
    async def old(messages: Messages) -> str:
        if "timeout" in messages[0]["text"]:
            status("T1", {})
            await asyncio.Event().wait()
        status("T1", options=result)
        try:
            broken()
        except ValueError:
            agenttrial.record_usage(input_tokens=812, output_tokens=64, cost_usd=0.1)
        return text

    @agenttrial.agent(version="new-bot")
    async def new(messages: Messages) -> str:
        if "refund" in messages[0]["text"]:
            raise RuntimeError(text)  # no usage: tokens and cost stay None
        agenttrial.record_usage(cost_usd=0.2)
        return ""

    results = await limited(
        run_suite(
            make_suite("refund", "timeout", runs=2),
            old=old,
            new=new,
            run_timeout_s=0.5,
            runs_dir=tmp_path,
        )
    )
    loaded = load_results(tmp_path / results.run_id)

    assert isinstance(loaded, RunResults)
    assert loaded == results
    assert loaded.model_dump_json() == results.model_dump_json()
    # The runs above were what they were meant to be.
    refund = loaded.tests["refund"]
    assert [conv.turns[-1].text for conv in refund.old] == [text, text]
    assert refund.old[0].turns[-1].tool_calls[0].result == result
    assert refund.old[0].turns[-1].tool_calls[1].error == f"ValueError: {text}"
    assert [conv.outcome.error for conv in refund.new] == [f"RuntimeError: {text}"] * 2
    assert refund.new[0].cost_usd is None
    assert all(conv.errored for conv in loaded.tests["timeout"].old)
    assert loaded.total_cost_usd == results.total_cost_usd == pytest.approx(0.6)


async def test_round_trip_of_partial_results(tmp_path: Path):
    @agenttrial.agent(version="old-bot")
    async def old(messages: Messages) -> str:
        agenttrial.record_usage(cost_usd=1.0)
        return "ok"

    results = await limited(
        run_suite(
            make_suite("refund", "balance", runs=2),
            old=old,
            new=quick("new-bot"),
            concurrency=1,
            max_cost_usd=0.5,
            runs_dir=tmp_path,
        )
    )
    loaded = load_results(tmp_path / results.run_id)
    assert loaded == results
    assert loaded.stopped_reason == "budget"
    assert (len(loaded.tests["refund"].old), loaded.tests["refund"].new) == (1, [])
    assert (loaded.tests["balance"].old, loaded.tests["balance"].new) == ([], [])


# Names that are not safe as file names


async def check_names(tmp_path: Path, old: str, new: str, *test_ids: str) -> None:
    """Everything loads back, every run has its own file, and nothing is misplaced."""
    # Deep down, so that a path with a few `..` still ends up inside tmp_path.
    runs_dir = tmp_path / "a" / "b" / "runs"
    results = await limited(
        run_suite(make_suite(*test_ids, runs=2), old=quick(old), new=quick(new), runs_dir=runs_dir)
    )
    assert (results.old_version, results.new_version) == (old, new)
    assert set(results.tests) == set(test_ids)
    for test_id, runs in results.tests.items():
        for version, convs in ((old, runs.old), (new, runs.new)):
            assert [conv.agent_version for conv in convs] == [version] * 2
            assert {conv.turns[-1].text for conv in convs} == {f"reply to input of {test_id}"}

    run_dir = runs_dir / results.run_id
    assert load_results(run_dir) == results

    everything = [path for path in tmp_path.rglob("*")]
    outside = [
        path
        for path in everything
        if not path.is_relative_to(run_dir) and not run_dir.is_relative_to(path)
    ]
    assert outside == []
    names = [name for name in files_in(run_dir) if name != "results.json"]
    assert len(names) == 4 * len(test_ids)
    assert all(name.endswith(".json") for name in names)
    # Also unique on file systems that ignore case or how an accent is written.
    folded = {unicodedata.normalize("NFC", name).casefold() for name in names}
    assert len(folded) == len(names)


@pytest.mark.parametrize(
    "version",
    [
        "feature/x",
        "../../evil",
        "../../../../evil",
        "..",
        ".",
        " ",
        "results.json",
        "Results.JSON",
        "v" * 300,
        "é" * 200,  # short enough in characters, too long in bytes
        "версия-२ 🙃",
        "back\\slash",
        "C:\\evil",
        "CON",
        "nul\x00byte",
        "line\nbreak",
        "trailing.",
        'a:b*c?"<>|',
        "%2e%2e",
    ],
    ids=ascii,
)
@pytest.mark.parametrize("side", ["old", "new"])
async def test_unsafe_version(version: str, side: str, tmp_path: Path):
    old, new = (version, "other") if side == "old" else ("other", version)
    await check_names(tmp_path, old, new, "refund")


async def test_absolute_path_as_version(tmp_path: Path):
    await check_names(tmp_path, str(tmp_path / "evil"), "v2", "refund")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("V1", "v1"),
        ("feature/x", "feature_x"),
        ("feature/x", "feature-x"),
        ("feature/x", "feature%2Fx"),
        ("feature/x", "feature\\x"),
        ("feature/x", "Feature/X"),
        ("..", "."),
        ("v" * 300 + "1", "v" * 300 + "2"),
        ("caf\u00e9", "cafe\u0301"),
        ("v1", "v1 "),
        ("v1", "v1."),
    ],
    ids=lambda name: ascii(name)[:20],
)
async def test_similar_versions_do_not_clash(old: str, new: str, tmp_path: Path):
    await check_names(tmp_path / "1", old, new, "refund")
    await check_names(tmp_path / "2", new, old, "refund")


@pytest.mark.parametrize(
    "test_ids",
    [
        ("Refund", "refund"),
        ("refund", "REFUND", "Refund"),
        ("t" * 300,),
        ("t" * 300 + "a", "t" * 300 + "b", "T" * 300 + "a"),
        ("CON", "con", "nul"),
    ],
    ids=lambda ids: "-".join(ids)[:20],
)
async def test_similar_and_long_test_ids_do_not_clash(test_ids: tuple[str, ...], tmp_path: Path):
    await check_names(tmp_path, "V1", "v1", *test_ids)


# Missing and damaged files


def refuse(run_dir: Path, *names: str) -> None:
    """`load_results` raises a ValueError that names the file."""
    with pytest.raises(ValueError) as caught:
        load_results(run_dir)
    for name in names:
        assert name in str(caught.value)


def cut_short(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


damages = pytest.mark.parametrize(
    "damage",
    [
        Path.unlink,
        cut_short,
        lambda path: path.write_bytes(b""),
        lambda path: path.write_bytes(b"\xff\xfe\x00"),
        lambda path: path.write_text("{}", encoding="utf-8"),
        lambda path: path.write_text("[]", encoding="utf-8"),
        lambda path: path.write_text("null", encoding="utf-8"),
    ],
    ids=["missing", "truncated", "empty", "not text", "no fields", "list", "null"],
)


@damages
async def test_damaged_results_json(damage: Callable[[Path], object], tmp_path: Path):
    run_dir = tmp_path / (await simple_run(tmp_path)).run_id
    damage(run_dir / "results.json")
    refuse(run_dir, "results.json")


@damages
async def test_damaged_conversation(damage: Callable[[Path], object], tmp_path: Path):
    run_dir = tmp_path / (await simple_run(tmp_path)).run_id
    damage(run_dir / "new-bot" / "refund" / "1.json")
    # Four files end in 0.json or 1.json: the message must say which one it is.
    refuse(run_dir, "new-bot", "refund", "1.json")


@pytest.mark.parametrize("change", [{"surprise": 1}, {"turns": []}, {"run_index": "first"}])
async def test_edited_conversation(change: dict[str, Any], tmp_path: Path):
    run_dir = tmp_path / (await simple_run(tmp_path)).run_id
    path = run_dir / "old-bot" / "refund" / "0.json"
    data = json.loads(path.read_bytes())
    path.write_text(json.dumps({**data, **change}), encoding="utf-8")
    refuse(run_dir, "old-bot", "refund", "0.json")


def edit_run_numbers(run_dir: Path, test_id: str, **sides: list[int]) -> None:
    """Change which runs of `test_id` results.json lists as `old` or `new`."""
    path = run_dir / "results.json"
    data = json.loads(path.read_bytes())
    assert data["tests"][test_id].keys() >= sides.keys()
    data["tests"][test_id].update(sides)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("numbers", [[0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 1]], ids=repr)
@pytest.mark.parametrize("side", ["old", "new"])
async def test_repeated_run_number_in_results_json(side: str, numbers: list[int], tmp_path: Path):
    # Every file is there and intact: only the list is wrong.
    run_dir = tmp_path / (await simple_run(tmp_path)).run_id
    edit_run_numbers(run_dir, "refund", **{side: numbers})
    refuse(run_dir, "results.json")


async def three_runs(runs_dir: Path) -> RunResults:
    """Like `simple_run`, with runs 0, 1 and 2."""
    suite = make_suite("refund", runs=3)
    return await limited(
        run_suite(suite, old=quick("old-bot"), new=quick("new-bot"), runs_dir=runs_dir)
    )


@pytest.mark.parametrize("numbers", [[1, 0], [2, 1, 0], [0, 2, 1], [1, 2, 0], [2, 0]], ids=repr)
@pytest.mark.parametrize("side", ["old", "new"])
async def test_run_numbers_out_of_order_in_results_json(
    side: str, numbers: list[int], tmp_path: Path
):
    # Every file is there and intact, and no number is repeated: only the order is wrong.
    run_dir = tmp_path / (await three_runs(tmp_path)).run_id
    edit_run_numbers(run_dir, "refund", **{side: numbers})
    refuse(run_dir, "results.json")


@pytest.mark.parametrize("numbers", [[0, 2], [1, 2], [2], [], [0, 1, 2]], ids=repr)
@pytest.mark.parametrize("side", ["old", "new"])
async def test_gaps_in_ascending_run_numbers_still_load(
    side: str, numbers: list[int], tmp_path: Path
):
    # A cancelled suite leaves such gaps.
    results = await three_runs(tmp_path)
    run_dir = tmp_path / results.run_id
    edit_run_numbers(run_dir, "refund", **{side: numbers})
    loaded = load_results(run_dir)
    assert [conv.run_index for conv in getattr(loaded.tests["refund"], side)] == numbers
    other = "new" if side == "old" else "old"
    assert getattr(loaded.tests["refund"], other) == getattr(results.tests["refund"], other)


async def test_same_run_numbers_in_old_and_new_and_in_other_tests_are_fine(tmp_path: Path):
    results = await limited(
        run_suite(
            make_suite("refund", "balance", runs=2),
            old=quick("old-bot"),
            new=quick("new-bot"),
            runs_dir=tmp_path,
        )
    )
    run_dir = tmp_path / results.run_id
    edit_run_numbers(run_dir, "refund", old=[0, 1], new=[0, 1])
    assert load_results(run_dir) == results


async def test_missing_conversation_folder(tmp_path: Path):
    run_dir = tmp_path / (await simple_run(tmp_path)).run_id
    for path in (run_dir / "old-bot" / "refund").iterdir():
        path.unlink()
    (run_dir / "old-bot" / "refund").rmdir()
    refuse(run_dir, "old-bot", "refund", ".json")


def test_missing_run_directory(tmp_path: Path):
    refuse(tmp_path / "20261225-140200-abcd", "20261225-140200-abcd")
    assert list(tmp_path.iterdir()) == []


def test_empty_run_directory(tmp_path: Path):
    refuse(tmp_path, "results.json")
