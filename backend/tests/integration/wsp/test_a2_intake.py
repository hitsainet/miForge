"""A2's backend half (feature 018 FTASKS 17.2/18.2/18.6; FR-018.27, .32, .33): the intake's
hash-chain check agrees with the engine's writer, ``a2_of`` validates the block, ``submissions/``
members are stored beside the run, and the experiment log is append-only and reaches the push."""

from __future__ import annotations

import copy
import json
import types
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from tests.integration.wsp.wsp_db import bundle_row, engine_at_head, run_row
from wsp import a2
from wsp.freeze import ACTION_LIMITS, DEFAULT_EVALUATIONS, DEFAULT_FITTING
from wsp.models import WspExperimentLog
from wsp.result_archive import SUBMISSION_NAME
from wsp_worker.miwsp_engine import a2 as engine_a2
from wsp_worker.miwsp_engine.transcript import TranscriptWriter

BLOCK = {
    "evaluations_used": 3,
    "evaluations_budget": 20,
    "candidates": 2,
    "editor_pick": 1,
    "never_evaluated": [2],
    "limits": {"cell_time_s": 20.0, "tool_chars": 4000, "malformed_retries": 2},
    "fitting": {
        "mode": "no_fitting",
        "solves": 0,
        "refused": 1,
        "scan": {"sources": 4, "flagged": [{"where": "cell", "call": "pinv", "line": 3}]},
    },
}


def _transcript(tmp_path: Path) -> bytes:
    path = tmp_path / "t.jsonl"
    writer = TranscriptWriter(path, {"provider": "miwsp_engine", "a2": 1}, chain=True)
    writer.write({"event": "turn", "n": 1})
    writer.write({"event": "evaluation", "weights_sha256": "b" * 64})
    writer.write({"event": "handoff", "messages": [{"content": "x"}, {"content": "my notes"}]})
    writer.close()
    return path.read_bytes()


def test_the_backend_verifies_the_chain_the_engine_writes(tmp_path: Path) -> None:
    raw = _transcript(tmp_path)
    assert a2.verify_chain(raw) is None
    assert a2.check_chain(raw) is True
    assert a2.notes_of(raw) == "my notes"


def test_an_altered_middle_line_is_refused_naming_it(tmp_path: Path) -> None:
    lines = _transcript(tmp_path).decode().splitlines()
    middle = json.loads(lines[2])
    middle["weights_sha256"] = "c" * 64
    lines[2] = json.dumps(middle)
    raw = ("\n".join(lines) + "\n").encode()
    assert a2.verify_chain(raw) == 2
    with pytest.raises(Exception, match="line 3"):
        a2.check_chain(raw)


def test_a_dropped_line_breaks_the_chain(tmp_path: Path) -> None:
    lines = _transcript(tmp_path).decode().splitlines()
    del lines[1]
    assert a2.verify_chain(("\n".join(lines) + "\n").encode()) == 1


def test_an_unchained_transcript_is_not_checked() -> None:
    raw = b'{"miwsp_transcript": 1}\n{"event": "turn"}\n'
    assert a2.verify_chain(raw) is None and a2.check_chain(raw) is False


def test_a2_of_reads_the_block_and_abstained() -> None:
    out = a2.a2_of({"a2": BLOCK, "stop_reason": "abstained"}, chained=True)
    assert out is not None
    assert out["abstained"] is True and out["transcript_chained"] is True
    assert out["editor_pick"] == 1 and out["never_evaluated"] == [2]
    assert out["fitting"]["scan"]["flagged"] == [{"where": "cell", "call": "pinv", "line": 3}]
    assert out["fitting"]["scan"]["blind_spot"] == "elementwise_hand_written_solve"
    assert a2.a2_of({}, chained=False) is None
    assert a2.a2_of({"a2": BLOCK, "stop_reason": "submitted"}, chained=False)["abstained"] is False


@pytest.mark.parametrize(
    "path,value",
    [
        (("evaluations_used",), -1),
        (("candidates",), 33),
        (("never_evaluated",), "0"),
        (("limits", "cell_time_s"), 0),
        (("fitting", "mode"), "anything"),
        (("fitting", "scan"), {"flagged": "x"}),
    ],
)
def test_a2_of_refuses_a_bad_block(path: tuple[str, ...], value: object) -> None:
    block = copy.deepcopy(BLOCK)
    target = block
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(Exception, match="a2"):
        a2.a2_of({"a2": block}, chained=False)


def test_submissions_are_stored_beside_the_run(tmp_path: Path) -> None:
    members = {
        "submissions/index.json": b"{}",
        "submissions/1/candidate.json": b'{"order": 1}',
        "submissions/2/patch/patch.json": b"{}",
        "result.json": b"{}",
    }
    assert all(SUBMISSION_NAME.match(n) for n in members if n.startswith("submissions/"))
    assert not SUBMISSION_NAME.match("submissions/../x")
    assert not SUBMISSION_NAME.match("submissions/0/candidate.json")
    assert a2.store_submissions(members, tmp_path) == 3
    assert (tmp_path / "submissions" / "1" / "candidate.json").read_bytes() == b'{"order": 1}'
    assert not (tmp_path / "result.json").exists()


def test_freeze_defaults_equal_the_engine_defaults() -> None:
    assert DEFAULT_EVALUATIONS == engine_a2.DEFAULT_EVALUATIONS
    assert DEFAULT_FITTING == "no_fitting"
    limits = engine_a2.Limits.of({})
    assert ACTION_LIMITS == {
        "cell_time_s": limits.cell_time_s,
        "tool_chars": limits.tool_chars,
        "malformed_retries": limits.malformed_retries,
    }


def _run(run_id: str, ref: str | None) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        run_id=run_id, caller_ref=ref, operation="repair", stop_reason="submitted", outcome=None
    )


def test_the_experiment_log_is_append_only_and_pushed(tmp_path: Path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        bundle_row(conn)
        run_row(conn)
    with Session(engine) as session:
        for i in range(1, 4):
            run = _run(f"wsp_00000000000{i}", "exp-1")
            a2.append_log_row(session, run, a2.log_row(run, {"editor_pick": i}, "n" * 5000))
        assert a2.append_log_row(session, _run("wsp_000000000009", None), {}) is None
        session.commit()
        pushed = a2.log_for_push(session, _run("wsp_000000000003", "exp-1"))
    assert [r["seq"] for r in pushed] == [1, 2]
    assert [r["run_id"] for r in pushed] == ["wsp_000000000001", "wsp_000000000002"]
    assert len(pushed[0]["notes"]) == a2.LOG_NOTES_CHARS
    with pytest.raises(sa.exc.DBAPIError, match="append-only"), engine.begin() as conn:
        conn.execute(sa.text("UPDATE mf_wsp_experiment_log SET seq = 9 WHERE seq = 1"))
    with engine.connect() as conn:
        count = conn.execute(sa.select(sa.func.count()).select_from(WspExperimentLog)).scalar()
    assert count == 3
    engine.dispose()
