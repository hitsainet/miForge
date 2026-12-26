"""Review findings 1-2 (2026-12-24): a reindex never empties an index whose root is not there.

``POST /reindex`` deletes before it reads. The preflight used to check only the checkpoint
root, and each per-run rebuilder deleted a run's rows BEFORE refusing ``run_log_absent`` - a
refusal the global rebuild catches and continues past, so the delete stood. Each test below
fails when its guard line is removed (controls recorded in the review notes).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.errors import Refusal


class RecordingSession:
    """Records every statement; a rebuilder that must not delete must not execute."""

    def __init__(self) -> None:
        self.executed: list[Any] = []

    def execute(self, statement: Any, *a: Any, **k: Any) -> Any:
        self.executed.append(statement)
        return None


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from core.config import reset_settings

    for name, sub in (
        ("CHECKPOINT_ROOT", "checkpoints"),
        ("TRAINER_STATE_ROOT", "state/trainer-state"),
        ("PARTS_ROOT", "parts"),
    ):
        monkeypatch.setenv(name, str(tmp_path / sub))
    for sub in ("checkpoints", "state/runs", "parts"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    reset_settings()
    yield tmp_path
    reset_settings()


def test_the_run_log_root_is_where_the_preflight_looks(roots: Path) -> None:
    from training.tasks import run_log_root

    assert run_log_root(None) == roots / "state" / "runs"


@pytest.mark.parametrize(
    ("missing", "code"),
    [
        ("checkpoints", "checkpoint_root_absent"),
        ("state/runs", "run_log_root_absent"),
        ("parts", "parts_root_absent"),
    ],
)
def test_every_root_the_rebuild_reads_is_preflighted(roots: Path, missing: str, code: str) -> None:
    from services.reindex import preflight_reindex

    assert preflight_reindex() == {"root": str(roots / "checkpoints")}
    (roots / missing).rmdir()
    with pytest.raises(Refusal) as caught:
        preflight_reindex()
    assert caught.value.code == code
    assert caught.value.details["path"] == str(roots / missing)


def test_the_step_rebuilder_refuses_before_it_deletes(tmp_path: Path) -> None:
    from training.step_record import rebuild_step_index

    session = RecordingSession()
    with pytest.raises(Refusal) as caught:
        rebuild_step_index(session, log_root=tmp_path, run_id="r1")
    assert caught.value.code == "run_log_absent"
    assert session.executed == [], "the run's steps were deleted before the refusal"


def test_the_batch_rebuilder_refuses_before_it_deletes(tmp_path: Path) -> None:
    from training.signals.batch_index import rebuild_batch_index

    session = RecordingSession()
    with pytest.raises(Refusal) as caught:
        rebuild_batch_index(session, log_root=tmp_path, run_id="r1")
    assert caught.value.code == "run_log_absent"
    assert session.executed == [], "the run's batches were deleted before the refusal"


def test_the_watchlist_rebuilder_keeps_a_run_with_no_log(tmp_path: Path) -> None:
    from training.watchlist.reindex import rebuild_watchlist_index

    session = RecordingSession()
    assert rebuild_watchlist_index(session, log_root=tmp_path, run_id="r1") == 0
    assert session.executed == []


def test_the_score_rebuild_refuses_an_absent_root_before_it_drops(tmp_path: Path) -> None:
    from services.scoring import reindex_scores as module

    session = RecordingSession()
    with pytest.raises(Refusal) as caught:
        module.reindex_scores(session, run_log_root=tmp_path / "absent")
    assert caught.value.code == "run_log_root_absent"
    assert session.executed == [], "scores were dropped with no log root to rebuild them from"


def test_a_score_rebuild_of_named_runs_empties_only_those(tmp_path: Path) -> None:
    from services.scoring import reindex_scores as module

    session = RecordingSession()
    module.reindex_scores(session, run_log_root=tmp_path, run_ids=["r2"])
    deletes = [str(s) for s in session.executed]
    assert len(deletes) == 2 and all("run_id IN" in d for d in deletes), deletes


def test_a_direct_reindex_does_not_drop_parts_with_the_root_absent(
    roots: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from services import reindex as service
    from services.parts import index as parts_index
    from tests.support.db import migrated_engine, session_for

    called: list[Path] = []
    monkeypatch.setattr(
        parts_index, "reindex_parts", lambda session, root: called.append(root) or None
    )
    (roots / "parts").rmdir()
    with session_for(migrated_engine(roots / "db")) as session:
        report = service.reindex(session, root=roots / "checkpoints")
    assert called == [], "the part index was rebuilt (emptied) from an absent root"
    assert report.parts == 0


def test_a_direct_reindex_skips_every_run_log_rebuilder_with_the_root_absent(
    roots: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from services import reindex as service
    from services.scoring import reindex_scores as scores_module
    from tests.support.db import migrated_engine, session_for
    from tests.support.jobs import insert_run
    from training import step_record

    called: list[str] = []
    monkeypatch.setattr(
        step_record, "rebuild_step_index", lambda *a, **k: called.append("steps") or 0
    )
    monkeypatch.setattr(
        scores_module, "reindex_scores", lambda *a, **k: called.append("scores") or {}
    )
    (roots / "state" / "runs").rmdir()
    engine = migrated_engine(roots / "db")
    with session_for(engine) as session:
        insert_run(session, "r1", status="completed")
    with session_for(engine) as session:
        report = service.reindex(session, root=roots / "checkpoints")
    assert called == []
    assert "run_log_root_absent" in [c for _, c, _ in report.refused]
