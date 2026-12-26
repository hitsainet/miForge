# ruff: noqa: F811  (the shared ``rig`` fixture is imported from test_fold_task)
"""D-026-P1: pack folds. A fold may name a pack version instead of a checkpoint; its base is the
newest non-fold checkpoint a run on that pack version wrote. The resolved base passes the same
``fold_not_proven`` guard as a named base (review 2, finding 1), the fold row records the pack, and
the list filters by it."""

from __future__ import annotations

import json
from typing import Any

import pytest

from core.errors import Refusal
from models.pack import Pack
from models.run import Run
from services import folds_service
from services.checkpoints import manifest
from services.checkpoints.paths import checkpoint_dir, run_dir
from services.folds import pack_base
from services.folds.equivalence import REPORT_NAME
from tests.unit.folds.test_fold_task import _request, _rows, rig  # noqa: F401
from workers import fold_tasks

PACK = "pk_000000000001"


def _pack(rig: Any, pack_id: str = PACK) -> None:
    s = rig["session"]
    s.add(Pack(id=pack_id, name=f"p-{pack_id}", version="1", valid=True))
    s.add(Run(id="base-run", run_type="change", status="running", pack_id=pack_id))
    s.commit()


def _pack_request(rig: Any, pack_id: str = PACK) -> dict[str, Any]:
    req = _request(rig)
    del req["base_checkpoint"]
    return {**req, "pack_id": pack_id}


def _perform(rig: Any, request: dict[str, Any]) -> dict[str, Any]:
    return fold_tasks.perform(
        rig["session"],
        request,
        reads=rig["reads"],
        download=rig["download"],
        root=rig["root"],
        created_at="2026-12-19T00:00:00Z",
    )


def test_the_pack_resolves_to_its_runs_newest_checkpoint(rig: Any) -> None:
    _pack(rig)
    assert pack_base.resolve_pack_base(rig["session"], PACK) == rig["base_name"]


def test_an_unknown_pack_refuses_by_name(rig: Any) -> None:
    with pytest.raises(Refusal) as exc:
        pack_base.resolve_pack_base(rig["session"], "pk_nope")
    assert exc.value.code == pack_base.PACK_NOT_FOUND


def test_a_pack_no_run_wrote_a_checkpoint_for_refuses(rig: Any) -> None:
    rig["session"].add(Pack(id="pk_empty", name="empty", version="1", valid=True))
    rig["session"].commit()
    with pytest.raises(Refusal) as exc:
        pack_base.resolve_pack_base(rig["session"], "pk_empty")
    assert exc.value.code == pack_base.PACK_HAS_NO_CHECKPOINT


def test_a_pack_fold_is_written_and_recorded_against_the_pack(rig: Any) -> None:
    _pack(rig)
    out = _perform(rig, _pack_request(rig))
    rows = {r["role"]: r for r in _rows(rig)}
    assert rows["fold"]["pack_id"] == PACK and rows["control"]["pack_id"] == PACK
    assert rows["fold"]["base_checkpoint_name"] == rig["base_name"]
    # Lineage: the folded checkpoint's parent is the resolved base; fold.json names the pack.
    folded = manifest.read(checkpoint_dir(out["fold_id"], 0, root=rig["root"]))
    assert folded["parent"] == rig["base_name"]
    record = json.loads((run_dir(out["fold_id"], root=rig["root"]) / "fold.json").read_text())
    assert record["pack_id"] == PACK
    listed = folds_service.listing(rig["session"], pack_id=PACK)
    assert {r["role"] for r in listed} == {"fold", "control"}
    assert folds_service.listing(rig["session"], pack_id="pk_other") == []


def test_a_checkpoint_fold_records_no_pack(rig: Any) -> None:
    _perform(rig, _request(rig))
    assert {r["pack_id"] for r in _rows(rig)} == {None}


@pytest.mark.parametrize(
    ("role", "verdict", "state"),
    [("fold", None, "unproven"), ("fold", "failed", "failed"), ("control", None, "control")],
)
def test_an_unproven_base_refuses_on_both_paths(
    rig: Any, monkeypatch: pytest.MonkeyPatch, role: str, verdict: str | None, state: str
) -> None:
    """Review 2, finding 1: a written fold (unproven, then failed) or its control is no base."""
    out = _perform(rig, _request(rig))
    fold_id = out["fold_id"] if role == "fold" else out["control_id"]
    name = out["checkpoint"] if role == "fold" else out["control_checkpoint"]
    if verdict is not None:
        (run_dir(fold_id, root=rig["root"]) / REPORT_NAME).write_text(
            json.dumps({"verdict": verdict})
        )
    before = len(_rows(rig))
    _pack(rig)
    monkeypatch.setattr(pack_base, "resolve_pack_base", lambda _s, _p: name)
    for request in (_pack_request(rig), {**_request(rig), "base_checkpoint": name}):
        with pytest.raises(Refusal) as exc:
            _perform(rig, request)
        assert exc.value.code == "fold_not_proven"
        assert exc.value.details["equivalence"] == state
    assert len(_rows(rig)) == before


def test_the_request_names_one_base_never_both_nor_neither() -> None:
    body = {"lens_slug": "l", "intervention_record_id": "r", "profile_id": "p"}
    with pytest.raises(ValueError):
        folds_service.FoldRequest(**body)
    with pytest.raises(ValueError):
        folds_service.FoldRequest(**body, base_checkpoint="a:1", pack_id=PACK)
    assert folds_service.FoldRequest(**body, pack_id=PACK).pack_id == PACK


def test_a_written_fold_and_its_control_are_indexed_at_once(rig: Any) -> None:
    from services.reindex import resolve_checkpoint

    out = _perform(rig, _request(rig))
    for name in (out["checkpoint"], out["control_checkpoint"]):
        assert resolve_checkpoint(rig["session"], name, root=rig["root"])["name"] == name
