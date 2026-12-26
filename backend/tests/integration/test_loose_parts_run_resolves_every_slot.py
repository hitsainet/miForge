"""A loose-parts run's test and retention sets become F4's evaluation slots  (2026-12-23).

``llama-adapter-024-11-2`` named its retention set in ``parts`` (no pack) and validated
clean: submit-time validation already reads a loose ``test_set`` / ``retention_set`` as the
run's evaluation sets (the E-16 held-out guard and the expectation check both count them).
But only a PACK's slots became F4's ``test_slot`` / ``retention_slot``, so the worker found no
set and refused ``evaluation_set_unresolvable`` at step 0, after the model had loaded. This
drives a loose-parts run through the real launch and then F4's first evaluation lookup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from core.config import reset_settings
from models.run import Run
from packs.settings import reset_pack_settings
from schemas.run_definition import RunDefinition
from services import run_launch
from services.scoring import entrypoint
from tests.support import pack_fixtures as fx
from tests.support.db import migrated_engine, session_for
from tests.support.expectation_fixtures import EXPECTATIONS
from training.signals.settings import reset_signal_settings
from workers.run_record import RUNS

RUN = "run-loose-slots"
DIGESTS = {"corpus": "4" * 64, "test_set": "5" * 64, "retention_set": "6" * 64}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("PACKS_ROOT", str(tmp_path / "packs"))
    monkeypatch.setenv("CHECKPOINT_ROOT", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("PARTS_ROOT", str(tmp_path / "parts"))
    monkeypatch.setenv("TRAINER_STATE_ROOT", str(tmp_path / "trainer-state"))
    monkeypatch.delenv("MIDATAWORKS_BASE_URL", raising=False)
    # The deployed value: validation now runs the worker's source preflight, which needs it.
    monkeypatch.setenv("SIGNAL_SFT_MASKING_POLICY", "completion_only")
    reset_signal_settings()
    reset_pack_settings()
    reset_settings()
    reset_signal_settings()
    engine = migrated_engine(tmp_path / "db")
    ids: dict[str, str] = {}
    with session_for(engine) as session:
        for kind, digest in DIGESTS.items():
            ids[kind], _prov = fx.import_external_part(
                session,
                parts_root=tmp_path / "parts",
                export_root=tmp_path / f"export-{kind}",
                origin=f"/data/operator/{kind}.jsonl",
                content_sha256=digest,
                set_kind=kind,
            )
        definition = RunDefinition(
            run_id=RUN,
            model_source={"mode": "load", "path": str(tmp_path / "checkpoints" / "base")},
            run_type="change",
            run_configuration={"learning_rate": 1e-5, "warmup_steps": 0, "batch_size": 1},
            signal_source={"source": "corpus"},
            scoring=dict(EXPECTATIONS),
            parts=[{"kind": kind, "part_id": ids[kind]} for kind in DIGESTS],
            retention_floor_override=0.5,
            stop_conditions=[{"condition": "step_count", "config": {"total": 4}}],
        )
        run_launch.launch(
            definition,
            session=session,
            enqueue=lambda run_id: None,
            log_root=tmp_path / "runs",
            budget=lambda *a, **k: {"param_count": 10, "gpu_uuid": None},
        )
        session.commit()
    yield engine, ids
    engine.dispose()
    reset_pack_settings()
    reset_settings()
    reset_signal_settings()


def _first_evaluation_spec(session: Any) -> Any:
    run = session.get(Run, RUN)
    block = entrypoint._with_pack_slots(
        session, run, (run.definition_resolved or {}).get(entrypoint.DEFINITION_KEY) or {}
    )
    return block, entrypoint.spec_from_definition(block, run_id=RUN)


def test_launch_records_the_loose_evaluation_slots(world: Any) -> None:
    engine, ids = world
    with session_for(engine) as session:
        resolved = session.execute(
            sa.select(RUNS.c.definition_resolved).where(RUNS.c.id == RUN)
        ).scalar_one()
    scoring = resolved[entrypoint.DEFINITION_KEY]
    assert scoring["test_slot"]["part_id"] == ids["test_set"]
    assert scoring["retention_slot"]["part_id"] == ids["retention_set"]


def test_a_loose_run_recorded_without_slots_resolves_them_at_evaluation(world: Any) -> None:
    """The shape llama-adapter-024-11-2 recorded: expectations, a floor, and no slots."""
    engine, ids = world
    with session_for(engine) as session:
        resolved = dict(
            session.execute(
                sa.select(RUNS.c.definition_resolved).where(RUNS.c.id == RUN)
            ).scalar_one()
        )
        resolved[entrypoint.DEFINITION_KEY] = {**EXPECTATIONS, "retention_floor_override": 0.5}
        session.execute(
            sa.update(RUNS).where(RUNS.c.id == RUN).values(definition_resolved=resolved)
        )
        session.commit()

    with session_for(engine) as session:
        scoring, spec = _first_evaluation_spec(session)
    assert scoring["test_slot"]["part_id"] == ids["test_set"]
    assert scoring["retention_slot"]["part_id"] == ids["retention_set"]
    assert spec.test_set is not None and spec.retention_set is not None
    assert spec.test_set.reference.part_id == ids["test_set"]
    assert spec.retention_set.reference.part_id == ids["retention_set"]
    assert spec.floor.value == 0.5
