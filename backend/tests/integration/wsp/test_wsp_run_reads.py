"""The WSP run reads added for agents on 2026-11-26 (the 019 P4 MCP gaps), through the production
app over a run the real driver and intake finished:

- ``GET /wsp/runs/{id}/record``: the run's list row, equal to what ``GET /wsp/runs`` serves for it,
  and its run document, equal to ``GET /wsp/runs/{id}``;
- ``GET /wsp/runs/{id}/transcript`` pages: ``offset``, ``limit`` and ``max_bytes`` bound a page,
  ``total`` and ``next_offset`` walk it, and without them the whole transcript is served;
- ``GET /wsp/runs/{id}/ledger``: each reservation and usage row of the run, with its endpoint,
  tokens, cost and times, totals over every row, its own cursors, and no row of another run.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.integration.wsp.test_dispatch import FakeWorker, World, _running, archive, build_world
from tests.integration.wsp.test_run_cause import _client
from tests.integration.wsp.wsp_db import NOW, insert
from wsp import live_transcript, runs, schemas
from wsp.dispatch import WorkerUnreachableError
from wsp.settings import get_wsp_settings
from wsp.worker_client import TranscriptRefusedError

LINES = [{"turn": i, "role": "assistant", "content": "x" * (100 * (i + 1))} for i in range(5)]


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    built = build_world(tmp_path, monkeypatch)
    yield built
    built.engine.dispose()
    get_wsp_settings.cache_clear()


@pytest.fixture()
def client(world: World, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return _client(world, monkeypatch)


def _finished(world: World, transcript: bytes) -> str:
    run_id, worker = _running(world)
    worker.state = "finished"
    worker.data = archive(
        worker.boot,
        run_id,
        **{
            "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
            "transcript.jsonl": transcript,
        },
    )
    actions = world.drive(worker)
    assert actions[0].startswith(f"collected:{run_id}:"), actions
    return run_id


def _transcript(lines: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(line) + "\n" for line in lines).encode()


# ----------------------------------------------------------------------------- the record


def test_the_record_is_the_list_row_and_the_run_document(world: World, client: TestClient) -> None:
    run_id = _finished(world, _transcript(LINES))
    answer = client.get(f"/api/v1/wsp/runs/{run_id}/record")
    assert answer.status_code == 200, answer.text
    record = answer.json()
    assert set(record) == {"run_id", "row", "document"}
    assert record["run_id"] == run_id
    (listed,) = [r for r in client.get("/api/v1/wsp/runs").json()["runs"] if r["run_id"] == run_id]
    assert record["row"] == listed
    assert record["document"] == client.get(f"/api/v1/wsp/runs/{run_id}").json()
    schemas.validate_run(record["document"])
    text = json.dumps(record)
    assert "price_" not in text and "key_fingerprint" not in text and "api_key" not in text


def test_the_record_of_an_unknown_run_is_refused_by_name(client: TestClient) -> None:
    answer = client.get("/api/v1/wsp/runs/wsp_000000000000/record")
    assert answer.status_code == 404, answer.text
    assert answer.json()["error"]["code"] == "wsp_run_not_found"


# ----------------------------------------------------------------------------- the transcript


def test_without_page_bounds_the_whole_transcript_is_served(
    world: World, client: TestClient
) -> None:
    run_id = _finished(world, _transcript(LINES))
    body = client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()
    assert body["entries"] == LINES
    assert (body["offset"], body["total"], body["next_offset"], body["partial"]) == (
        0,
        5,
        None,
        False,
    )


def test_limit_and_offset_walk_the_transcript_in_pages(world: World, client: TestClient) -> None:
    run_id = _finished(world, _transcript(LINES))
    seen: list[dict[str, Any]] = []
    offset: int | None = 0
    pages = 0
    while offset is not None:
        body = client.get(
            f"/api/v1/wsp/runs/{run_id}/transcript", params={"offset": offset, "limit": 2}
        ).json()
        assert len(body["entries"]) <= 2 and body["total"] == 5 and body["offset"] == offset
        seen.extend(body["entries"])
        offset = body["next_offset"]
        pages += 1
    assert seen == LINES and pages == 3


def test_max_bytes_bounds_a_page_but_never_empties_it(world: World, client: TestClient) -> None:
    run_id = _finished(world, _transcript(LINES))
    sizes = [len(json.dumps(line, separators=(",", ":")).encode()) for line in LINES]
    budget = sizes[0] + sizes[1]  # exactly the first two entries
    body = client.get(
        f"/api/v1/wsp/runs/{run_id}/transcript", params={"max_bytes": max(budget, 1024)}
    ).json()
    taken = len(body["entries"])
    assert sum(sizes[:taken]) <= max(budget, 1024) < sum(sizes[: taken + 1])
    assert body["next_offset"] == taken
    # A page whose first entry alone exceeds the budget still carries it.
    big = [{"turn": 0, "content": "y" * 5000}, {"turn": 1}]
    run_big = _finished(world, _transcript(big))
    body = client.get(f"/api/v1/wsp/runs/{run_big}/transcript", params={"max_bytes": 1024}).json()
    assert body["entries"] == big[:1] and body["next_offset"] == 1


@pytest.mark.parametrize(
    "params", [{"limit": 0}, {"limit": 201}, {"max_bytes": 1023}, {"offset": -1}]
)
def test_an_unbounded_or_negative_page_is_refused(
    world: World, client: TestClient, params: dict[str, int]
) -> None:
    run_id = _finished(world, _transcript(LINES))
    answer = client.get(f"/api/v1/wsp/runs/{run_id}/transcript", params=params)
    assert answer.status_code == 422, answer.text


# ----------------------------------------------------------------------------- the ledger


def _ledger_rows(world: World, run_id: str, endpoint: str, n: int, base: int) -> None:
    with world.engine.begin() as conn:
        for i in range(n):
            at = NOW + dt.timedelta(seconds=base + i)
            insert(
                conn,
                "mf_wsp_reservations",
                run_id=run_id,
                endpoint_id=endpoint,
                external=False,
                worst_case_usd=0,
                worst_case_tokens=4096,
                created_at=at,
                settled_at=at + dt.timedelta(seconds=1),
                settled_cost_usd=0,
            )
            insert(
                conn,
                "mf_wsp_usage",
                run_id=run_id,
                seq=i,
                endpoint_id=endpoint,
                input_tokens=1000 + i,
                output_tokens=20 + i,
                cost_usd="0.000100",
                at=at,
                outcome="served",
                http_status=200,
                latency_ms=500,
            )


def test_the_ledger_serves_each_row_with_its_endpoint_and_totals(
    world: World, client: TestClient
) -> None:
    mine = _finished(world, _transcript(LINES))
    other = _finished(world, _transcript(LINES))
    _ledger_rows(world, mine, "ep-local", 3, 0)
    _ledger_rows(world, other, "ep-other", 2, 100)
    answer = client.get(f"/api/v1/wsp/runs/{mine}/ledger")
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["run_id"] == mine and body["status"] == "completed"
    assert [u["seq"] for u in body["usage"]] == [0, 1, 2]
    assert {u["endpoint_id"] for u in body["usage"]} == {"ep-local"}
    assert [(u["input_tokens"], u["output_tokens"]) for u in body["usage"]] == [
        (1000, 20),
        (1001, 21),
        (1002, 22),
    ]
    assert body["usage"][0]["cost_usd"] == pytest.approx(0.0001)
    assert body["usage"][0]["at"] and body["usage"][0]["outcome"] == "served"
    assert len(body["reservations"]) == 3
    assert all(r["endpoint_id"] == "ep-local" and r["settled_at"] for r in body["reservations"])
    assert body["reservations"][0]["worst_case_tokens"] == 4096
    assert body["totals"] == {
        "reservations": 3,
        "reservations_open": 0,
        "settled_cost_usd": 0.0,
        "usage_rows": 3,
        "input_tokens": 3003,
        "output_tokens": 63,
        "cost_usd": pytest.approx(0.0003),
        "endpoint_ids": ["ep-local"],
    }
    assert (body["more_usage"], body["more_reservations"]) == (False, False)
    text = json.dumps(body)
    assert other not in text and "ep-other" not in text
    assert "price_" not in text and "prompt" not in text


def test_the_ledger_pages_on_its_own_cursors(world: World, client: TestClient) -> None:
    run_id = _finished(world, _transcript(LINES))
    _ledger_rows(world, run_id, "ep-local", 5, 0)
    first = client.get(f"/api/v1/wsp/runs/{run_id}/ledger", params={"limit": 2}).json()
    assert [u["seq"] for u in first["usage"]] == [0, 1] and first["more_usage"] is True
    assert len(first["reservations"]) == 2 and first["more_reservations"] is True
    last_id = first["reservations"][-1]["id"]
    rest = client.get(
        f"/api/v1/wsp/runs/{run_id}/ledger",
        params={"after_seq": 1, "after_reservation_id": last_id, "limit": 200},
    ).json()
    assert [u["seq"] for u in rest["usage"]] == [2, 3, 4] and rest["more_usage"] is False
    assert len(rest["reservations"]) == 3 and all(r["id"] > last_id for r in rest["reservations"])
    assert rest["totals"]["usage_rows"] == 5  # totals count every row, not the page


def test_the_ledger_of_a_run_with_no_calls_is_empty_not_missing(
    world: World, client: TestClient
) -> None:
    run_id = _finished(world, _transcript(LINES))
    body = client.get(f"/api/v1/wsp/runs/{run_id}/ledger").json()
    assert body["usage"] == [] and body["reservations"] == []
    assert body["totals"]["usage_rows"] == 0 and body["totals"]["endpoint_ids"] == []


# ----------------------------------------------------------------------------- lineage (fix 6)


def _no_candidate(world: World, kind: str, **body: Any) -> str:
    """One run of ``kind`` through the real driver and intake that leaves no patch, so no
    candidate: its document's lineage can only come from the run document's own fallback."""
    world.body = {**world.body, **body}
    run_id = world.queue(kind=kind)
    worker = FakeWorker()
    world.drive(worker)
    worker.state = "finished"
    worker.data = archive(
        worker.boot,
        run_id,
        **{"result.json": json.dumps({"stop_reason": "submitted"}).encode()},
    )
    world.drive(worker)
    assert world.run(run_id)["outcome"] == "no_change", world.run(run_id)
    return run_id


def _manifest(world: World) -> dict[str, Any]:
    from wsp.models import WspBundle

    with world.factory() as session:
        (bundle,) = session.query(WspBundle).all()
        return dict(bundle.manifest)


def test_a_zero_start_run_with_no_candidate_names_the_zeroed_start(
    world: World, client: TestClient, tmp_path: Path
) -> None:
    """2026-11-28 (fix 6, run wsp_3417a18bc85d, phase-2 E7): a ``create`` session without
    ``keep_weights`` edits zeroed tensors, so its lineage parent is ``bundle_zeroed``, named by the
    zeroed tensors' digest, as its candidate would have recorded it (``lineage.lineage_parent``,
    which reads the heads file). E7 left no candidate and read ``bundle``, the request's parent."""
    from wsp.lineage import zeroed_sha256
    from wsp.weight_ops.st_io import read_safetensors

    run_id = _no_candidate(world, "create")
    document = client.get(f"/api/v1/wsp/runs/{run_id}").json()
    manifest = _manifest(world)
    heads = read_safetensors(tmp_path / "bundle" / "heads.safetensors")
    assert document["candidate_id"] is None and document["run_sha256"] is None
    assert document["lineage"]["parent"] == {
        "kind": "bundle_zeroed",
        "ref": zeroed_sha256(manifest, heads),
    }
    assert document["lineage"]["parent"]["ref"] != manifest["bundle_sha256"]
    schemas.validate_run(document)
    record = client.get(f"/api/v1/wsp/runs/{run_id}/record").json()
    assert record["document"]["lineage"]["parent"]["kind"] == "bundle_zeroed"


@pytest.mark.parametrize(
    ("kind", "body"),
    [("repair", {}), ("create", {"keep_weights": True})],
)
def test_a_run_that_starts_from_the_bundle_names_the_bundle(
    world: World, client: TestClient, kind: str, body: dict[str, Any]
) -> None:
    """The fallback changes only a zero start: a repair, and a create that keeps the weights,
    still name the bundle."""
    run_id = _no_candidate(world, kind, **body)
    document = client.get(f"/api/v1/wsp/runs/{run_id}").json()
    assert document["lineage"]["parent"] == {
        "kind": "bundle",
        "ref": _manifest(world)["bundle_sha256"],
    }


# ----------------------------------------------------------------------------- the ceiling (fix 7)


@pytest.mark.parametrize("lowered", [True, False])
def test_a_ceiling_a_cut_off_reply_lowered_reaches_the_run_row(
    world: World, client: TestClient, lowered: bool
) -> None:
    """2026-11-28 (fix 7, run wsp_3417a18bc85d): the engine block's ``output_ceiling_lowered_to``
    through the real intake to the run's row: its ``output_ceiling_tokens`` and
    ``output_ceiling_lowered``, as the list row and the record serve them. Absent, the push's
    figures stand."""
    run_id, worker = _running(world)
    pushed = world.run(run_id)
    engine = {
        "action_protocol": pushed["action_protocol"] or "tool_calls",
        "handoffs": 0,
        "refused_turns": 1,
        "kernel_restarts": 0,
        **({"output_ceiling_lowered_to": 4_096} if lowered else {}),
    }
    worker.state = "finished"
    worker.data = archive(
        worker.boot,
        run_id,
        **{"result.json": json.dumps({"stop_reason": "submitted", "engine": engine}).encode()},
    )
    world.drive(worker)
    row = client.get(f"/api/v1/wsp/runs/{run_id}/record").json()["row"]
    if lowered:
        assert (row["output_ceiling_tokens"], row["output_ceiling_lowered"]) == (4_096, True)
    else:
        assert (row["output_ceiling_tokens"], row["output_ceiling_lowered"]) == (
            pushed["output_ceiling_tokens"],
            pushed["output_ceiling_lowered"],
        )
        assert row["output_ceiling_tokens"] is not None


# ------------------------------------------------------------ gap 8: a running run's transcript


@dataclass
class LiveWorker:
    """The supervisor's ``GET /transcript``, as ``wsp.worker_client.HttpWorker.transcript``."""

    run_id: str
    boot_id: str
    data: bytes
    calls: list[str] = field(default_factory=list)
    fails: bool = False
    refuses: bool = False
    whole: int | None = None

    def transcript(self) -> tuple[str, str, bytes, int]:
        self.calls.append("transcript")
        if self.refuses:
            raise TranscriptRefusedError("transcript.jsonl: a symlink, not a regular file")
        if self.fails:
            raise WorkerUnreachableError("GET /transcript: ConnectError")
        whole = len(self.data) if self.whole is None else self.whole
        return self.run_id, self.boot_id, self.data, whole

    def close(self) -> None:
        self.calls.append("close")


def _live(
    world: World, monkeypatch: pytest.MonkeyPatch, data: bytes, **over: Any
) -> tuple[str, LiveWorker, list[str]]:
    monkeypatch.setenv("WSP_WORKER_URL", "http://worker.test:9000")
    get_wsp_settings.cache_clear()
    run_id, fake = _running(world)
    live = LiveWorker(over.get("run_id", run_id), over.get("boot_id", fake.boot), data)
    live.fails = over.get("fails", False)
    live.refuses = over.get("refuses", False)
    live.whole = over.get("whole")
    urls: list[str] = []

    def worker_for(url: str) -> LiveWorker:
        urls.append(url)
        return live

    monkeypatch.setattr(live_transcript, "_default_worker", worker_for)
    return run_id, live, urls


HEADER = {"provider": "miwsp_engine", "construct_text": 2, "measure_reserve": 1}


def test_a_running_runs_transcript_is_served_as_written_so_far(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _transcript([HEADER, *LINES[:2]]) + b'{"turn": 9, "role": "assi'
    run_id, live, urls = _live(world, monkeypatch, written)
    answer = client.get(f"/api/v1/wsp/runs/{run_id}/transcript", params={"limit": 2})
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["in_progress"] is True and body["live_unavailable"] is None
    assert body["transcript_sha256"] is None
    assert body["entries"] == [HEADER, LINES[0]]  # the header first; paged
    assert body["total"] == 3 and body["next_offset"] == 2  # the line being written left out
    assert body["partial"] is False
    assert live.calls == ["transcript", "close"]
    assert urls == ["http://worker.test:9000"]


def test_a_worker_running_another_run_is_not_served(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _, _ = _live(world, monkeypatch, _transcript([HEADER]), boot_id="0" * 32)
    body = client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()
    assert body["in_progress"] is True and body["entries"] == []
    assert body["live_unavailable"] == "the worker is not running this run"


def test_the_same_boot_running_another_run_is_not_served(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-12-18 (control N3): the boot matches, the run does not: nothing is served."""
    run_id, live, _ = _live(world, monkeypatch, _transcript([HEADER, *LINES]), run_id="wsr_other")
    assert live.boot_id  # the boot the run holds, unchanged
    body = client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()
    assert body["in_progress"] is True and body["entries"] == [] and body["total"] == 0
    assert body["live_unavailable"] == "the worker is not running this run"


def test_a_transcript_the_worker_refused_says_so_and_serves_nothing(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-12-18: a symlinked, hard-linked or oversized live transcript is a refusal the
    answer names, never an empty transcript read as "nothing written yet"."""
    run_id, _, _ = _live(world, monkeypatch, b"", refuses=True)
    body = client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()
    assert body["in_progress"] is True and body["entries"] == []
    assert body["live_unavailable"].startswith("the worker refused the transcript")
    assert "symlink" in body["live_unavailable"]


def test_a_live_read_longer_than_its_cap_says_truncated(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _transcript([HEADER, *LINES])
    run_id, _, _ = _live(world, monkeypatch, data, whole=len(data) + 1)
    body = client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()
    assert body["truncated"] is True and body["live_unavailable"] is None
    assert body["entries"] == [HEADER, *LINES]


def test_a_live_read_within_its_cap_is_not_truncated(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _, _ = _live(world, monkeypatch, _transcript([HEADER, *LINES]))
    assert client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()["truncated"] is False


def test_an_unreachable_worker_says_why(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _, _ = _live(world, monkeypatch, b"", fails=True)
    body = client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()
    assert body["in_progress"] is True and body["entries"] == []
    assert body["live_unavailable"].startswith("the worker did not answer")


def test_a_finished_run_serves_its_stored_transcript_not_the_worker(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = _finished(world, _transcript(LINES))
    monkeypatch.setattr(live_transcript, "_default_worker", lambda url: pytest.fail(url))
    body = client.get(f"/api/v1/wsp/runs/{run_id}/transcript").json()
    assert body["in_progress"] is False and body["transcript_sha256"] is not None
    assert body["entries"] == LINES
    assert body["truncated"] is False


# ------------------------------------------------------------------ gap 9: the time split


SPLIT = {"editor_s": 120.5, "programs_s": 3300.0, "measure_s": 40.25, "session_s": 3500.0}


def _finished_with(world: World, result: dict[str, Any], lines: list[dict[str, Any]]) -> str:
    run_id, worker = _running(world)
    worker.state = "finished"
    worker.data = archive(
        worker.boot,
        run_id,
        **{
            "result.json": json.dumps({"stop_reason": "submitted", **result}).encode(),
            "transcript.jsonl": _transcript(lines),
        },
    )
    actions = world.drive(worker)
    assert actions[0].startswith(f"collected:{run_id}:"), actions
    return run_id


def test_the_time_split_is_on_the_row_and_the_progress(world: World, client: TestClient) -> None:
    measured = {"event": "submitted_measured", "measured": True, "took_s": 12.5}
    run_id = _finished_with(world, {"time_split": SPLIT}, [HEADER, measured])
    row = client.get(f"/api/v1/wsp/runs/{run_id}/record").json()["row"]
    assert row["time_split"] == {
        **SPLIT,
        "submitted_measured": True,
        "submitted_measure_s": 12.5,
        "submitted_reason": None,
        "submitted_left_s": None,
        "submitted_needed_s": None,
    }
    progress = client.get(f"/api/v1/wsp/runs/{run_id}/progress").json()
    assert progress["time_split"] == row["time_split"]
    assert "time_split" not in client.get(f"/api/v1/wsp/runs/{run_id}").json()


def test_unmeasured_weights_say_the_time_left_and_needed(world: World, client: TestClient) -> None:
    line = {
        "event": "submitted_measured",
        "measured": False,
        "reason": "no_time",
        "left_s": 3.0,
        "needed_s": 905.0,
    }
    run_id = _finished_with(world, {"time_split": SPLIT}, [HEADER, line])
    split = client.get(f"/api/v1/wsp/runs/{run_id}/record").json()["row"]["time_split"]
    assert split["submitted_measured"] is False and split["submitted_reason"] == "no_time"
    assert (split["submitted_left_s"], split["submitted_needed_s"]) == (3.0, 905.0)


def test_a_run_from_before_gap_9_has_no_time_split(world: World, client: TestClient) -> None:
    run_id = _finished(world, _transcript(LINES))
    assert client.get(f"/api/v1/wsp/runs/{run_id}/record").json()["row"]["time_split"] is None


@pytest.mark.parametrize(
    "split",
    [
        {**SPLIT, "extra_s": 1.0},
        {**SPLIT, "editor_s": -1.0},
        {**SPLIT, "editor_s": "1"},
        [1, 2],
    ],
)
def test_a_malformed_time_split_refuses_the_result(world: World, split: Any) -> None:
    run_id, worker = _running(world)
    worker.state = "finished"
    worker.data = archive(
        worker.boot,
        run_id,
        **{
            "result.json": json.dumps({"stop_reason": "submitted", "time_split": split}).encode(),
            "transcript.jsonl": _transcript([HEADER]),
        },
    )
    actions = world.drive(worker)
    assert not actions[0].startswith(f"collected:{run_id}:"), actions


@pytest.mark.parametrize(
    "line",
    [
        # N13: a reason the split cannot name.
        {"event": "submitted_measured", "measured": False, "reason": "hostile"},
        # N16: "measured" must be the JSON true, not a truthy number.
        {"event": "submitted_measured", "measured": 1, "took_s": 1.0},
    ],
)
def test_a_hostile_submitted_measured_line_refuses_the_split(line: dict[str, Any]) -> None:
    """Review 2026-12-18 (controls N13, N16): the worker's line is untrusted."""
    with pytest.raises(Exception, match="submitted_measured reason"):
        runs.time_split_of({"time_split": SPLIT}, _transcript([HEADER, line]))


# ----------------------------------------------------------------------------- A2 (018 17.2/18.7)

A2_BLOCK = {
    "evaluations_used": 2,
    "evaluations_budget": 20,
    "candidates": 1,
    "editor_pick": 1,
    "never_evaluated": [],
    "limits": {"cell_time_s": 20.0, "tool_chars": 4000, "malformed_retries": 2},
    "fitting": {
        "mode": "no_fitting",
        "solves": 0,
        "refused": 0,
        "scan": {"sources": 1, "flagged": []},
    },
}


def _chained(lines: list[dict[str, Any]]) -> bytes:
    from wsp import a2

    out, previous = [], a2.GENESIS
    for i, line in enumerate(lines):
        body = {**line, a2.CHAIN_KEY: a2.CHAIN_VERSION} if i == 0 else dict(line)
        previous = a2.link_of(previous, body)
        out.append(json.dumps({**body, a2.LINK_KEY: previous}) + "\n")
    return "".join(out).encode()


def _a2_finished(world: World, transcript: bytes, stop_reason: str = "abstained") -> str:
    run_id, worker = _running(world)
    worker.state = "finished"
    worker.data = archive(
        worker.boot,
        run_id,
        **{
            "result.json": json.dumps({"stop_reason": stop_reason, "a2": A2_BLOCK}).encode(),
            "transcript.jsonl": transcript,
            "submissions/index.json": b'{"miwsp_submissions": 1}',
            "submissions/1/candidate.json": b'{"order": 1}',
        },
    )
    world.drive(worker)
    return run_id


def test_an_a2_result_is_on_the_row_and_the_progress(world: World, client: TestClient) -> None:
    run_id = _a2_finished(world, _chained([HEADER, LINES[0]]))
    record = client.get(f"/api/v1/wsp/runs/{run_id}/record").json()
    row = record["row"]
    assert row["a2"]["abstained"] is True and row["a2"]["transcript_chained"] is True
    assert row["a2"]["editor_pick"] == 1 and row["a2"]["evaluations_used"] == 2
    # 016 31.5 (FR-016.56, migration 0054): abstained is stored as it is.
    assert record["document"]["stop_reason"] == "abstained"
    assert "a2" not in record["document"]
    assert client.get(f"/api/v1/wsp/runs/{run_id}/progress").json()["a2"] == row["a2"]
    directory = runs.run_dir(get_wsp_settings(), run_id)
    assert (directory / "submissions" / "1" / "candidate.json").read_bytes() == b'{"order": 1}'
    assert (directory / "submissions" / "index.json").is_file()


def test_a_broken_chain_stores_nothing(world: World, client: TestClient) -> None:
    raw = _chained([HEADER, LINES[0], LINES[1]]).decode().splitlines()
    middle = json.loads(raw[1])
    middle["tampered"] = True
    raw[1] = json.dumps(middle)
    run_id = _a2_finished(world, ("\n".join(raw) + "\n").encode(), "submitted")
    row = client.get(f"/api/v1/wsp/runs/{run_id}/record").json()["row"]
    assert row["a2"] is None
    assert row["status"] == "failed"
    assert "hash chain breaks at line 2" in row["failure"]["message"]
    directory = runs.run_dir(get_wsp_settings(), run_id)
    assert not (directory / "submissions").exists()


def test_an_experiments_log_row_reaches_its_next_runs_push(world: World) -> None:
    """FR-018.32: a finished A2 run of an experiment appends one log row; the experiment's next
    run is pushed with it (offered to the editor as quoted data only)."""
    world.body = {**world.body, "caller_ref": "exp-a2"}
    first = _a2_finished(world, _chained([HEADER, LINES[0]]), "submitted")
    second = world.queue()
    worker = FakeWorker()
    world.drive(worker)
    assert worker.pushed is not None and worker.pushed["run_id"] == second
    log = worker.pushed["spec"]["experiment_log"]
    assert [(r["seq"], r["run_id"], r["editor_pick"]) for r in log] == [(1, first, 1)]
