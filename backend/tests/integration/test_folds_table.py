"""FR-026.8: a written fold indexes as a checkpoint row with its ``fold_id`` and a null signal
source, from its manifest (ADR-004), through the same upsert the rebuild uses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from services.checkpoints.index import upsert_from_manifest
from tests.support import tiny_fold_models
from tests.support.db import migrated_engine
from tests.unit.folds.conftest import stamp_manifest
from tests.unit.folds.test_fold_patch import _write
from training.runtypes import fold


def test_a_fold_indexes_with_its_fold_id(tmp_path: Path) -> None:
    base = tiny_fold_models.write(tmp_path / "base", "llama")
    stamp_manifest(base)
    scope = fold.Scope(kind="write", layers=(0,), positions="all", primitive="projective_ablation")
    d = fold.unit_directions([np.random.default_rng(2).normal(size=16)])
    written = _write(base, tmp_path, scope, d)
    engine = migrated_engine(tmp_path / "db")
    with Session(engine) as session:
        row = upsert_from_manifest(session, written.directory, root=tmp_path / "ckpt")
        assert row.fold_id == "fold_aaaaaaaaaaaa"
        assert row.signal_source is None
        assert row.parent == "tiny/llama:base-run:step-5"
        session.rollback()
    engine.dispose()
