"""026 FTASKS 4.4 (FR-026.14, M16): an unproven or failed fold, or a folded control, is refused
``fold_not_proven`` as a run's base - a branch or continue (``resume_plan``) and a ``resume_from``
(``resolve_resume_from``). Real folds are written by the production task (``rig``); the verdict is
the report file the session writes.

There is no pack path to guard: a pack holds no checkpoint (``packs/definition.py``), so nothing
in a pack can hand a fold on; recorded in the controls record."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from core.canonical import write_canonical
from core.errors import Refusal
from services.checkpoints import resume
from services.checkpoints.paths import run_dir
from services.folds import equivalence
from tests.unit.folds.test_fold_task import _perform, rig  # noqa: F401 - the fixture

pytestmark = pytest.mark.usefixtures("rig")


def _verdict(rig: Any, fold_id: str, verdict: str) -> None:  # noqa: F811
    write_canonical(
        run_dir(fold_id, root=rig["root"]) / equivalence.REPORT_NAME,
        {"fold_id": fold_id, "verdict": verdict},
    )


def _branch(rig: Any, run_id: str) -> Any:  # noqa: F811
    return resume.branch_plan(run_id, 0, new_run_id="next-run", root=rig["root"])


def _resume_from(rig: Any, run_id: str) -> Any:  # noqa: F811
    return resume.resolve_resume_from(SimpleNamespace(run_id=run_id, step=0), root=rig["root"])


@pytest.mark.parametrize("use", [_branch, _resume_from])
def test_m16_an_unproven_or_failed_fold_is_no_runs_base(rig: Any, use: Any) -> None:  # noqa: F811
    out = _perform(rig)
    fid = "fold_aaaaaaaaaaaa"
    with pytest.raises(Refusal) as err:
        use(rig, fid)
    assert err.value.code == "fold_not_proven"
    assert err.value.details["equivalence"] == "unproven"
    _verdict(rig, fid, "failed")
    with pytest.raises(Refusal) as err:
        use(rig, fid)
    assert err.value.details["equivalence"] == "failed"
    _verdict(rig, fid, "proven")
    use(rig, fid)  # a proven fold is a base like any checkpoint
    # The control is never handed on, even with a "proven" report beside it.
    _verdict(rig, out["control_id"], "proven")
    with pytest.raises(Refusal) as err:
        use(rig, out["control_id"])
    assert err.value.code == "fold_not_proven"
    assert err.value.details["equivalence"] == "control"


def test_an_ordinary_checkpoint_is_untouched_by_the_guard(rig: Any) -> None:  # noqa: F811
    plan = resume.branch_plan("base-run", 5, new_run_id="next-run", root=rig["root"])
    assert plan.parent == rig["base_name"]


def test_the_session_reads_the_folds_weights_from_its_manifest(rig: Any) -> None:  # noqa: F811
    """The candidate phases' required weights come from the manifests the task wrote."""
    import sqlalchemy as sa

    from services.checkpoints import manifest
    from services.checkpoints.paths import checkpoint_dir
    from training.runtypes.tables import FOLDS

    out = _perform(rig)
    session = rig["session"]
    fold = session.execute(sa.select(FOLDS).where(FOLDS.c.role == "fold")).one()._mapping
    control = session.execute(sa.select(FOLDS).where(FOLDS.c.role == "control")).one()._mapping
    want = manifest.read(checkpoint_dir(fold["id"], 0, root=rig["root"]))["weights_sha256"]
    cwant = manifest.read(checkpoint_dir(out["control_id"], 0, root=rig["root"]))["weights_sha256"]
    assert (
        equivalence.required_state(fold, control, "candidate", root=rig["root"]).weights_sha256
        == want
    )
    got = equivalence.required_state(
        fold, control, "candidate_control", root=rig["root"]
    ).weights_sha256
    assert got == cwant != want


def test_reindex_restores_the_verdict_from_the_report_file(rig: Any) -> None:  # noqa: F811
    from services import fold_record
    from services.checkpoints import manifest
    from services.checkpoints.paths import checkpoint_dir

    _perform(rig)
    fid = "fold_aaaaaaaaaaaa"
    doc = {"fold_id": fid, "verdict": "proven"}
    digest = write_canonical(run_dir(fid, root=rig["root"]) / equivalence.REPORT_NAME, doc)
    row = fold_record.row_from_disk(
        manifest.read(checkpoint_dir(fid, 0, root=rig["root"])), run_dir(fid, root=rig["root"])
    )
    assert row is not None
    assert (row.equivalence, row.report_sha256) == ("proven", digest)


def test_the_reload_proof_reads_the_folds_write_time_from_its_manifest(
    rig: Any,  # noqa: F811
) -> None:
    """The floor's reload proof compares ``loaded_at`` with the fold's write time: the
    ``created_at`` the production task wrote into the fold's manifest."""
    _perform(rig)
    assert equivalence._written_at({"id": "fold_aaaaaaaaaaaa"}, root=rig["root"]) == (
        "2026-12-19T00:00:00Z"
    )
