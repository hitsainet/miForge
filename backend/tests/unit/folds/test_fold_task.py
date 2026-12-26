"""FTASKS 3.3/3.4: the fold task, its ``mf_folds`` rows, the control fold, the rebuild from disk,
and the lineage's ``folded`` reason.

The task is driven through :func:`workers.fold_tasks.perform` with the four sibling reads stubbed
(``reads``) and the Hub download stubbed (``download``); everything else is the production path:
the index, :func:`training.runtypes.fold.plan`, :func:`training.runtypes.fold_lens.fetch_lens`, the
direction recompute and the atomic writer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import Refusal
from services import fold_record, weights_identity
from services.checkpoints import manifest
from services.checkpoints.index import upsert_from_manifest
from services.checkpoints.paths import checkpoint_dir, run_dir
from tests.support import tiny_fold_models
from tests.support.db import migrated_engine
from tests.unit.folds.conftest import stamp_manifest
from training.runtypes import fold
from training.runtypes.tables import FOLDS
from workers import fold_tasks

torch = pytest.importorskip("torch")

GATE = {
    "model_id": "llama",
    "decision": "go",
    "rationale": "r",
    "blocking": False,
    "has_bands": True,
    "gate": {"state": "go"},
    "decided_at": "2026-12-17T20:11:00Z",
}
RECORD = {"recipe": "r1", "control": {"k": 1, "seed": 7}, "control_outcome": {"excess": 0.0}}
TOKEN_IDS = [3, 5]


def _lens(path: Path, seed: int = 0) -> tuple[Path, np.ndarray]:
    j = np.random.default_rng(seed).normal(size=(16, 16))
    torch.save({"J": {0: torch.tensor(j)}, "d_model": 16, "source_layers": [0]}, str(path))
    return path, j


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Reads:
    def __init__(self, *, gate: dict[str, Any], profile: dict[str, Any], document: dict[str, Any]):
        self._gate, self._profile, self._document = gate, profile, document
        self.calls: list[tuple[str, str]] = []

    def gate(self, slug: str) -> dict[str, Any]:
        self.calls.append(("gate", slug))
        return self._gate

    def records(self, slug: str) -> dict[str, Any]:
        self.calls.append(("records", slug))
        return {"slug": slug, "lens_sha256": self._profile["lens_sha256"], "records": [RECORD]}

    def lens_document(self, slug: str) -> dict[str, Any]:
        self.calls.append(("document", slug))
        return self._document

    def publications(self, slug: str) -> list[dict[str, Any]]:
        """F7: the lens's Hub location comes from miWorkbench's publications, by digest."""
        self.calls.append(("publications", slug))
        sha = self._profile["lens_sha256"]
        return [
            {
                "repo": "org/lens",
                "revision": "abc123",
                "path_in_repo": "",
                "files": ["lens_jacobian_lens.pt"],
                "shipped_lens_sha256": sha,
                "local_lens_sha256": sha,
                "published_at": "2026-12-18T00:00:00Z",
                "published_by": None,
            }
        ]

    def profile(self, profile_id: str) -> dict[str, Any]:
        self.calls.append(("profile", profile_id))
        return self._profile


@pytest.fixture()
def rig(tmp_path: Path) -> Any:
    root = tmp_path / "ckpt"
    base = tiny_fold_models.write(checkpoint_dir("base-run", 5, root=root), "llama")
    doc = stamp_manifest(base)
    lens, j = _lens(tmp_path / "lens_jacobian_lens.pt")
    profile = {
        "id": "jp_000000000001",
        "scope": "write",
        "layers": [0],
        "positions": "all",
        "primitive": "projective_ablation",
        "direction_basis": "jacobian_pullback",
        "lens_sha256": _sha(lens),
        "tokens": [{"token": "a", "ids": TOKEN_IDS, "role": "target"}],
    }
    document = {
        "weights_identity": weights_identity.identity_for_checkpoint(base),
    }
    engine = migrated_engine(tmp_path / "db")
    session = Session(engine)
    upsert_from_manifest(session, base, root=root)
    session.commit()
    downloads: list[Any] = []

    def download(location: Any) -> Path:
        downloads.append(location)
        return lens

    yield {
        "root": root,
        "base": base,
        "base_name": doc["name"],
        "lens": lens,
        "j": j,
        "profile": profile,
        "gate": _bound(profile),
        "reads": _Reads(gate=_bound(profile), profile=profile, document=document),
        "session": session,
        "download": download,
        "downloads": downloads,
        "tmp": tmp_path,
    }
    session.close()
    engine.dispose()


def _bound(profile: dict[str, Any]) -> dict[str, Any]:
    """The recorded gate, bound to the profile's lens (R1: ``bound.lens_sha256``)."""
    return {**GATE, "bound": {"lens_sha256": profile["lens_sha256"]}}


def _request(rig: Any) -> dict[str, Any]:
    return {
        "fold_id": "fold_aaaaaaaaaaaa",
        "base_checkpoint": rig["base_name"],
        "lens_slug": "llama-lens",
        "intervention_record_id": fold.record_id(RECORD),
        "profile_id": rig["profile"]["id"],
    }


def _perform(rig: Any, **kw: Any) -> dict[str, Any]:
    return fold_tasks.perform(
        rig["session"],
        _request(rig),
        reads=kw.get("reads", rig["reads"]),
        download=kw.get("download", rig["download"]),
        root=rig["root"],
        created_at="2026-12-19T00:00:00Z",
    )


def _rows(rig: Any) -> list[dict[str, Any]]:
    with rig["session"].bind.connect() as c:
        return [dict(r._mapping) for r in c.execute(sa.select(FOLDS).order_by(FOLDS.c.role))]


def test_a_fold_writes_the_fold_and_its_control_with_two_rows(rig: Any) -> None:
    out = _perform(rig)
    rows = {r["role"]: r for r in _rows(rig)}
    assert set(rows) == {"fold", "control"}
    f, c = rows["fold"], rows["control"]
    assert f["id"] == "fold_aaaaaaaaaaaa" and f["outcome"] == "written"
    assert f["equivalence"] == "unproven" and f["control_of"] is None
    assert c["control_of"] == f["id"] and c["id"] == out["control_id"] != f["id"]
    assert (
        f["checkpoint_name"] == out["checkpoint"]
        and c["checkpoint_name"] == out["control_checkpoint"]
    )
    assert f["gate_decision"] == "go" and f["lens_sha256"] == rig["profile"]["lens_sha256"]
    assert f["base_checkpoint_name"] == rig["base_name"]
    fdoc = manifest.read(checkpoint_dir(f["id"], 0, root=rig["root"]))
    cdoc = manifest.read(checkpoint_dir(c["id"], 0, root=rig["root"]))
    assert fdoc["applied_patch"]["role"] == "fold" and cdoc["applied_patch"]["role"] == "control"
    assert f["patch_digest"] == fdoc["applied_patch"]["patch_sha256"]
    # The record files beside each checkpoint (the rebuild's input).
    for r in (f, c):
        assert (run_dir(r["id"], root=rig["root"]) / fold_record.RECORD_NAME).is_file()
    # Every sibling read made once, for the request's ids.
    assert sorted(rig["reads"].calls) == sorted(
        [
            ("profile", "jp_000000000001"),
            ("records", "llama-lens"),
            ("document", "llama-lens"),
            ("publications", "llama-lens"),
            ("gate", "llama-lens"),
        ]
    )


def test_the_fold_directions_come_from_the_fetched_lens(rig: Any) -> None:
    """The wiring of fetch_lens: one download for the document's location, and the written
    directions are ``J^T u`` of THAT lens, not of anything else."""
    _perform(rig)
    assert len(rig["downloads"]) == 1
    assert (
        rig["downloads"][0].repo_id == "org/lens"
        and rig["downloads"][0].filename == "lens_jacobian_lens.pt"
    )
    from wsp.weight_ops.st_io import read_safetensors

    emb = read_safetensors(rig["base"] / "model.safetensors")["lm_head.weight"].values64()
    u = emb[TOKEN_IDS].mean(axis=0)
    v = rig["j"].T @ u
    expected = fold.unit_directions([v / np.linalg.norm(v)])
    doc = manifest.read(checkpoint_dir("fold_aaaaaaaaaaaa", 0, root=rig["root"]))
    assert doc["applied_patch"]["intervention"]["directions_sha256"] == fold.directions_sha256(
        expected
    )


def test_a_lens_that_is_not_the_profiles_refuses_and_is_recorded(rig: Any) -> None:
    other, _ = _lens(rig["tmp"] / "other.pt", seed=9)
    with pytest.raises(Refusal) as caught:
        _perform(rig, download=lambda _loc: other)
    assert caught.value.code == "fold_lens_digest_mismatch"
    rows = _rows(rig)
    assert [(r["role"], r["outcome"], r["refusal_code"]) for r in rows] == [
        ("fold", "refused", "fold_lens_digest_mismatch")
    ]
    assert not checkpoint_dir("fold_aaaaaaaaaaaa", 0, root=rig["root"]).exists()


def test_a_plan_refusal_raises_and_writes_no_row(rig: Any) -> None:
    reads = _Reads(
        gate={**rig["gate"], "decision": "no_go"},
        profile=rig["profile"],
        document=rig["reads"]._document,
    )
    with pytest.raises(Refusal) as caught:
        _perform(rig, reads=reads)
    assert caught.value.code == fold.LENS_NOT_GATED
    assert _rows(rig) == []
    assert rig["downloads"] == []


def test_a_served_block_output_profile_is_refused_by_the_task(rig: Any) -> None:
    profile = {k: v for k, v in rig["profile"].items() if k != "scope"}
    reads = _Reads(gate=rig["gate"], profile=profile, document=rig["reads"]._document)
    with pytest.raises(Refusal) as caught:
        _perform(rig, reads=reads)
    assert caught.value.code == fold.PROFILE_SCOPE_BLOCK_OUTPUT


def test_a_crash_mid_write_records_interrupted(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("killed")

    monkeypatch.setattr(fold, "publish_fold", boom)
    with pytest.raises(RuntimeError):
        _perform(rig)
    assert [(r["role"], r["outcome"]) for r in _rows(rig)] == [("fold", "interrupted")]


def _no_pair_on_disk(rig: Any, control_id: str | None = None) -> None:
    root = rig["root"]
    assert not run_dir("fold_aaaaaaaaaaaa", root=root).exists()
    assert not list(root.rglob(fold_record.RECORD_NAME))
    assert {p.parent.parent.name for p in root.rglob("manifest.json")} == {"base-run"}


def test_a_control_write_that_fails_leaves_no_fold(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1 item 1: the fold published, then the control's write raised. No fold checkpoint, no
    ``fold.json``, and the row is ``interrupted``, never a bare ``written``."""
    real = fold.publish_fold

    def control_dies(prepared: Any, **kw: Any) -> Any:
        if prepared.role == "control":
            raise RuntimeError("disk full")
        return real(prepared, **kw)

    monkeypatch.setattr(fold, "publish_fold", control_dies)
    with pytest.raises(RuntimeError):
        _perform(rig)
    assert [(r["role"], r["outcome"]) for r in _rows(rig)] == [("fold", "interrupted")]
    _no_pair_on_disk(rig)


def test_a_control_write_refused_leaves_no_fold(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1 item 1, the refusal path: a REFUSAL raised by the control's write (after the fold
    landed) records ``refused`` and still leaves no fold on disk."""
    real = fold.publish_fold

    def control_refused(prepared: Any, **kw: Any) -> Any:
        if prepared.role == "control":
            from core.errors import refuse

            raise refuse("checkpoint_file_set_invalid", "refused at the commit")
        return real(prepared, **kw)

    monkeypatch.setattr(fold, "publish_fold", control_refused)
    with pytest.raises(Refusal):
        _perform(rig)
    assert [(r["outcome"], r["refusal_code"]) for r in _rows(rig)] == [
        ("refused", "checkpoint_file_set_invalid")
    ]
    _no_pair_on_disk(rig)


def test_a_control_that_cannot_be_built_publishes_nothing(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1 item 1: both patches are built and validated before either is published."""
    real = fold.prepare_fold
    published: list[str] = []
    real_publish = fold.publish_fold

    def control_refused(base_dir: Any, **kw: Any) -> Any:
        if kw["role"] == "control":
            from core.errors import refuse

            raise refuse("fold_no_change", "no change")
        return real(base_dir, **kw)

    def spy(prepared: Any, **kw: Any) -> Any:
        published.append(prepared.role)
        return real_publish(prepared, **kw)

    monkeypatch.setattr(fold, "prepare_fold", control_refused)
    monkeypatch.setattr(fold, "publish_fold", spy)
    with pytest.raises(Refusal):
        _perform(rig)
    assert published == []
    assert [(r["outcome"], r["refusal_code"]) for r in _rows(rig)] == [
        ("refused", "fold_no_change")
    ]
    _no_pair_on_disk(rig)


def test_a_row_failure_after_both_landed_records_both_written(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1 item 7 (M8): the ``written despite the interrupt`` branch. Both checkpoints and record
    files landed and the first row insert raised: both rows are recorded ``written`` from disk."""
    real = fold_record.record
    calls = {"n": 0}

    def flaky(session: Any, row: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database went away")
        real(session, row)

    monkeypatch.setattr(fold_record, "record", flaky)
    with pytest.raises(RuntimeError):
        _perform(rig)
    rows = {r["role"]: r for r in _rows(rig)}
    assert {k: v["outcome"] for k, v in rows.items()} == {"fold": "written", "control": "written"}
    assert rows["control"]["control_of"] == rows["fold"]["id"] == "fold_aaaaaaaaaaaa"
    fdoc = manifest.read(checkpoint_dir("fold_aaaaaaaaaaaa", 0, root=rig["root"]))
    assert rows["fold"]["checkpoint_name"] == fdoc["name"]
    assert rows["fold"]["patch_digest"] == fdoc["applied_patch"]["patch_sha256"]


def test_a_unembedding_profile_fetches_no_lens(rig: Any) -> None:
    """R1 item 9: ``unembedding_row_mean_unit`` needs no lens matrix, so nothing is downloaded."""
    profile = {**rig["profile"], "direction_basis": "unembedding_row_mean_unit"}
    reads = _Reads(gate=rig["gate"], profile=profile, document=rig["reads"]._document)
    out = _perform(rig, reads=reads)
    assert out["outcome"] == "written"
    assert rig["downloads"] == []


def test_a_lost_row_is_rebuilt_from_the_manifest_and_record_file(rig: Any) -> None:
    _perform(rig)
    before = {r["id"]: r for r in _rows(rig)}
    session = rig["session"]
    session.execute(sa.delete(FOLDS))
    session.commit()
    assert fold_record.rebuild(session, rig["root"]) == 2
    session.commit()
    after = {r["id"]: r for r in _rows(rig)}
    drop = ("created_at", "updated_at")
    assert {k: {f: v for f, v in r.items() if f not in drop} for k, r in after.items()} == {
        k: {f: v for f, v in r.items() if f not in drop} for k, r in before.items()
    }
    # Present rows are kept, never duplicated.
    assert fold_record.rebuild(session, rig["root"]) == 0


def test_reindex_rebuilds_the_fold_rows(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The wiring: ``reindex`` itself restores the rows (not only ``fold_record.rebuild``)."""
    from services import reindex

    _perform(rig)
    session = rig["session"]
    session.execute(sa.delete(FOLDS))
    session.commit()
    monkeypatch.setattr("services.parts.index.reindex_parts", _no_parts)
    report = reindex.reindex(session, root=rig["root"])
    session.commit()
    assert report.folds == 2
    assert {r["role"] for r in _rows(rig)} == {"fold", "control"}


def _no_parts(*_a: Any, **_k: Any) -> Any:
    from services.parts.index import PartReindexReport

    return PartReindexReport()


def test_the_fold_is_a_folded_boundary_and_the_parent_is_unchanged(rig: Any) -> None:
    from core.canonical import sha256_of_file
    from services.checkpoints import lineage

    before = sha256_of_file(rig["base"] / "model.safetensors")
    _perform(rig)
    assert sha256_of_file(rig["base"] / "model.safetensors") == before
    chain = lineage.walk("fold_aaaaaaaaaaaa", 0, root=rig["root"])
    node = chain.nodes[0]
    assert node.fold_id == "fold_aaaaaaaaaaaa"
    assert (node.stale_lens_boundary, node.stale_lens_reason) == (True, "folded")
    assert chain.nodes[1].name == rig["base_name"]


class TestTheTaskIsInTheLiveRegistry:
    def test_registered_through_celerys_loader(self) -> None:
        from workers.celery_app import celery_app

        celery_app.loader.import_default_modules()
        assert fold_tasks.TASK_FOLD in celery_app.tasks

    def test_the_module_is_named_in_the_workers_include(self) -> None:
        from workers.celery_app import TASK_MODULES, celery_app

        assert "workers.fold_tasks" in TASK_MODULES
        assert tuple(celery_app.conf.include) == TASK_MODULES

    def test_it_routes_to_a_queue_with_no_card(self) -> None:
        from workers.celery_app import QUEUE_DEFAULT, queue_for

        assert queue_for(fold_tasks.TASK_FOLD) == QUEUE_DEFAULT


def test_the_tree_marks_the_fold_folded(rig: Any) -> None:
    """3.4, the tree half: the index row's ``fold_id`` makes the reason ``folded``."""
    from services import reindex

    _perform(rig)
    session = rig["session"]
    for rid in ("fold_aaaaaaaaaaaa",):
        upsert_from_manifest(session, checkpoint_dir(rid, 0, root=rig["root"]), root=rig["root"])
    session.commit()
    tree = reindex.checkpoint_tree(session, root=rig["root"])
    nodes = {n["name"]: n for n in tree["nodes"]}
    fold_name = manifest.read(checkpoint_dir("fold_aaaaaaaaaaaa", 0, root=rig["root"]))["name"]
    assert (nodes[fold_name]["stale_lens_boundary"], nodes[fold_name]["stale_lens_reason"]) == (
        True,
        "folded",
    )
