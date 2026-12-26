"""016 FR-016.56 (WR-47; FTASKS 31.5): miForge keeps the best admissible candidate of a session
as the run's result, records the editor's pick beside it, and a session with nothing admissible
stops ``abstained``. Every patch under ``submissions/`` is verified at intake (it was only stored
before). Driven through the real driver and intake (``test_evaluate``'s world)."""

# ruff: noqa: F811 - ``ev`` is test_evaluate's fixture, imported and used by name
from __future__ import annotations

import json
from typing import Any

import sqlalchemy as sa

from tests.integration.wsp.test_dispatch import FakeWorker, archive
from tests.integration.wsp.test_evaluate import Ev, ev  # noqa: F401 - the fixture
from wsp.weight_ops.patch import build_patch, manifest_text
from wsp.weight_ops.st_io import read_safetensors
from wsp.weight_ops.tensor import from_values


def _patch(ev: Ev, name: str, change) -> dict[str, bytes]:
    tensors = read_safetensors(ev.tmp_path / "bundle" / "heads.safetensors")
    values = change(tensors[name].values64().copy())
    built = build_patch(
        tensors,
        {name: from_values(tensors[name].dtype, values)},
        bundle_base_sha256=ev.manifest["bundle_sha256"],
        parent={"kind": "bundle", "ref": ev.manifest["bundle_sha256"], "patch_sha256": None},
        parent_patch_sha256=None,
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-19T05:00:00Z",
    )
    assert built is not None
    return {
        "patch.json": manifest_text(dict(built.manifest)).encode(),
        "edit.npz": built.arrays,
    }


def bias(delta: float):
    def change(v):
        v[0] += delta
        return v

    return change


def negate(v):
    return -v


def _session(
    ev: Ev,
    patches: list[dict[str, bytes]],
    *,
    pick: int,
    stop: str = "submitted",
    repeat_first: bool = False,
):
    """One session whose ``submissions/`` holds ``patches`` in order; the top-level patch is the
    editor's pick (as the engine writes it)."""
    members: dict[str, bytes] = {}
    candidates = []
    for order, p in enumerate(patches, start=1):
        members[f"submissions/{order}/patch/patch.json"] = p["patch.json"]
        members[f"submissions/{order}/patch/edit.npz"] = p["edit.npz"]
        doc = {"order": order, "kind": "submit", "label": None, "changed_entries": 1}
        members[f"submissions/{order}/candidate.json"] = json.dumps(doc).encode()
        candidates.append(doc)
    if repeat_first:
        candidates.append(dict(candidates[0]))
    index = {
        "miwsp_submissions": 1,
        "editor_pick": pick,
        "never_evaluated": [],
        "candidates": candidates,
    }
    members["submissions/index.json"] = json.dumps(index).encode()
    top = patches[pick - 1]
    members["patch/patch.json"] = top["patch.json"]
    members["patch/edit.npz"] = top["edit.npz"]
    members["result.json"] = json.dumps({"stop_reason": stop}).encode()
    run_id = ev.world.queue()
    worker = FakeWorker()
    ev.world.drive(worker)
    worker.state = "finished"
    worker.data = archive(worker.boot, run_id, **members)
    ev.world.drive(worker)
    return run_id, ev.world.run(run_id)


def _rows(ev: Ev, run_id: str) -> list[dict[str, Any]]:
    with ev.world.engine.connect() as conn:
        rows = conn.execute(
            sa.text(
                'SELECT candidate_order AS "order", admissible, editor_pick, kept, patch_sha256, '
                "practice_gain, update_norm, reason FROM mf_wsp_submissions WHERE run_id = :r "
                "ORDER BY candidate_order"
            ),
            {"r": run_id},
        )
        return [dict(r._mapping) for r in rows]


def _candidate_patch(ev: Ev, run_id: str) -> str | None:
    with ev.world.engine.connect() as conn:
        return conn.execute(
            sa.text("SELECT patch_sha256 FROM mf_wsp_candidates WHERE run_id = :r"), {"r": run_id}
        ).scalar_one_or_none()


def test_a_better_earlier_submission_is_kept_and_the_editors_pick_recorded(ev: Ev) -> None:
    """A (a bias shift: practice AUROC unchanged) then B (the weight negated: below the
    parent): miForge keeps A, the editor picked B."""
    run_id, run = _session(
        ev, [_patch(ev, "bias", bias(0.1)), _patch(ev, "weight", negate)], pick=2
    )
    assert run["outcome"] == "candidate", run["failure"]
    rows = _rows(ev, run_id)
    assert [
        (r["order"], bool(r["admissible"]), bool(r["kept"]), bool(r["editor_pick"])) for r in rows
    ] == [
        (1, True, True, False),
        (2, False, False, True),
    ]
    assert rows[1]["practice_gain"] < 0 and "below the parent" in rows[1]["reason"]
    assert _candidate_patch(ev, run_id) == rows[0]["patch_sha256"]
    assert run["stop_reason"] == "submitted"


def test_equal_gains_keep_the_smaller_update(ev: Ev) -> None:
    run_id, _ = _session(
        ev, [_patch(ev, "bias", bias(0.25)), _patch(ev, "bias", bias(0.1))], pick=1
    )
    rows = _rows(ev, run_id)
    assert rows[0]["practice_gain"] == rows[1]["practice_gain"]
    assert [bool(r["kept"]) for r in rows] == [False, True]
    assert rows[1]["update_norm"] < rows[0]["update_norm"]
    assert _candidate_patch(ev, run_id) == rows[1]["patch_sha256"]


def test_the_kept_candidate_is_not_the_last_submission(ev: Ev) -> None:
    """FR-016.56: three admissible submissions with equal practice gains; the middle one moves the
    weights least, so it is kept although the editor submitted another after it."""
    run_id, _ = _session(
        ev,
        [
            _patch(ev, "bias", bias(0.25)),
            _patch(ev, "bias", bias(0.1)),
            _patch(ev, "bias", bias(0.3)),
        ],
        pick=3,
    )
    rows = _rows(ev, run_id)
    assert [bool(r["kept"]) for r in rows] == [False, True, False]
    assert _candidate_patch(ev, run_id) == rows[1]["patch_sha256"]


def test_a_session_whose_only_submission_is_not_admissible_stops_abstained(ev: Ev) -> None:
    """The only submission edits a frozen (non-editable) tensor: refused at verification, so
    nothing is admissible; the run stops ``abstained``, not ``submitted``, with no candidate."""
    run_id, run = _session(ev, [_patch(ev, "mean", bias(0.5))], pick=1)
    assert run["stop_reason"] == "abstained"
    assert run["outcome"] == "no_change"
    assert _candidate_patch(ev, run_id) is None
    [row] = _rows(ev, run_id)
    assert not row["admissible"] and row["reason"].startswith("wsp_")


def test_an_index_listing_one_order_twice_keeps_one_row(ev: Ev) -> None:
    """A2 review 2026-12-19: ``submissions/index.json`` naming an order twice once wrote two rows
    with one (run_id, candidate_order) key, and the intake failed on the primary key; the repeat
    is ignored and the run still keeps its candidate."""
    run_id, run = _session(
        ev,
        [_patch(ev, "bias", bias(0.1)), _patch(ev, "bias", bias(0.25))],
        pick=1,
        repeat_first=True,
    )
    assert run["outcome"] == "candidate", run["failure"]
    assert [r["order"] for r in _rows(ev, run_id)] == [1, 2]


def test_a_kept_candidate_that_is_not_the_editors_pick_is_reproduced_by_its_replay(ev: Ev) -> None:
    """A2 review 2026-12-19 (FR-016.56 x FR-018.29): a replay re-runs the session, whose top-level
    patch is the editor's PICK, while the candidate is the one miForge KEPT. The replay's own
    ``submissions/<kept order>`` patch rebuilds the candidate; comparing only the top-level patch
    refused every such candidate ``wsp_candidate_not_reproduced``."""
    import shutil

    from tests.integration.wsp.test_evaluate import scorer
    from tests.integration.wsp.test_reproduce import (
        ON,
        _finish_replay,
        _refusal,
        _replayable,
        _replays,
    )
    from wsp import lineage
    from wsp.settings import get_wsp_settings

    run_id, run = _session(
        ev,
        [
            _patch(ev, "bias", bias(0.25)),
            _patch(ev, "bias", bias(0.1)),
            _patch(ev, "bias", bias(0.3)),
        ],
        pick=3,
    )
    assert [bool(r["kept"]) for r in _rows(ev, run_id)] == [False, True, False]
    with ev.world.engine.connect() as conn:
        cid = str(
            conn.execute(
                sa.text("SELECT candidate_id FROM mf_wsp_candidates WHERE run_id = :r"),
                {"r": run_id},
            ).scalar_one()
        )
    sha = str(run["request_sha256"])
    _replayable(ev, run_id)
    _refusal(ev, cid, sha)
    [(replay_id, _)] = _replays(ev, run_id)
    # The replay stores what its intake stores: the top-level patch (the editor's pick, order 3)
    # and every submission under the same relative paths.
    settings = get_wsp_settings()
    source, target = lineage.patch_dir(settings, run_id), lineage.patch_dir(settings, replay_id)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "submissions", target / "submissions")
    shutil.copyfile(
        source / "submissions" / "3" / "patch" / "patch.json", target / lineage.STORED_PATCH_JSON
    )
    shutil.copyfile(
        source / "submissions" / "3" / "patch" / "edit.npz", target / lineage.STORED_PATCH_ARRAYS
    )
    _finish_replay(ev, replay_id, reproduced=False, patch="1" * 64)
    assert ev.evaluate(cid, sha, scorer(ev), **ON)["value"] in ("improved", "not_significant")


def _chained(ev: Ev, *, alter: bool) -> bytes:
    from wsp_worker.miwsp_engine.transcript import TranscriptWriter

    path = ev.tmp_path / f"chained-{alter}.jsonl"
    writer = TranscriptWriter(path, {"provider": "miwsp_engine", "a2": 1}, chain=True)
    writer.write({"event": "turn", "n": 1})
    writer.write({"event": "evaluation", "weights_sha256": "b" * 64})
    writer.close()
    lines = path.read_bytes().decode().splitlines()
    if alter:
        middle = json.loads(lines[2])
        middle["weights_sha256"] = "c" * 64
        lines[2] = json.dumps(middle)
    return ("\n".join(lines) + "\n").encode()


def test_the_intake_refuses_a_broken_transcript_chain_and_keeps_nothing(ev: Ev) -> None:
    """A2 review 2026-12-19 (FR-018.33): the intake itself verifies the chain (the check was
    tested only by calling ``a2.check_chain``; hard-wiring ``chained = True`` at intake survived).
    An altered event fails the run ``wsp_result_invalid`` and no candidate is recorded; the same
    archive with the chain intact keeps its candidate."""
    for alter in (False, True):
        p = _patch(ev, "bias", bias(0.25))
        run_id = ev.world.queue()
        worker = FakeWorker()
        ev.world.drive(worker)
        worker.state = "finished"
        worker.data = archive(
            worker.boot,
            run_id,
            **{
                "patch/patch.json": p["patch.json"],
                "patch/edit.npz": p["edit.npz"],
                "transcript.jsonl": _chained(ev, alter=alter),
                "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
            },
        )
        ev.world.drive(worker)
        run = ev.world.run(run_id)
        if not alter:
            assert run["outcome"] == "candidate", run["failure"]
            continue
        assert run["status"] == "failed"
        failure = run["failure"]
        failure = json.loads(failure) if isinstance(failure, str) else failure
        assert failure["code"] == "wsp_result_invalid", failure
        assert "chain" in failure["message"]
        assert _candidate_patch(ev, run_id) is None
