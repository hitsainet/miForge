"""A pack run resolves EVERY slot at run time the way validation did  (2026-12-21).

``calib-lfm25-act-1024b``: after the corpus fix (64ebb22e) the run got past its source and
refused ``evaluation_set_unresolvable`` at its first evaluation - the pack's ``test_set`` and
``retention_set`` slots never became F4's ``test_slot`` / ``retention_slot``. This drives a
pack whose material slots are external parts (as the calibration pack's are) through the
real launch, then each run-time consumer: the source's parts and F4's first evaluation
lookup, both through ``run_definition.resolve_run_parts``.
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
from services import run_definition, run_launch
from services.scoring import entrypoint
from tests.support import pack_fixtures as fx
from tests.support.db import migrated_engine, session_for
from tests.support.expectation_fixtures import EXPECTATIONS
from training import run_driver
from training.signals.settings import reset_signal_settings
from workers.run_record import RUNS

RUN = "run-pack-slots"
DIGESTS = {"corpus": "1" * 64, "test_set": "2" * 64, "retention_set": "3" * 64}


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
        fx.import_contract_part(
            session, parts_root=tmp_path / "parts", export_root=tmp_path / "export-prompt"
        )
        slots: dict[str, Any] = {}
        for kind, digest in DIGESTS.items():
            ids[kind], prov = fx.import_external_part(
                session,
                parts_root=tmp_path / "parts",
                export_root=tmp_path / f"export-{kind}",
                origin=f"/data/operator/{kind}.jsonl",
                content_sha256=digest,
                set_kind=kind,
            )
            slots[kind] = fx.external_slot(
                origin=prov["source"],
                content_sha256=digest,
                retrieved_at=prov["retrieved_at"],
                floor=0.5 if kind == "retention_set" else None,
            )
        fx.commit(session, fx.definition(slots=fx.valid_slots(**slots)))
        definition = RunDefinition(
            run_id=RUN,
            model_source={"mode": "load", "path": str(tmp_path / "checkpoints" / "base")},
            run_type="change",
            run_configuration={"learning_rate": 1e-5, "warmup_steps": 0, "batch_size": 1},
            signal_source={"source": "corpus"},
            scoring=dict(EXPECTATIONS),
            pack={"pack_id": "notary-md", "version": "1"},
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
    yield engine, ids, definition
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


def test_launch_records_the_packs_evaluation_slots(world: Any) -> None:
    engine, ids, _ = world
    with session_for(engine) as session:
        resolved = session.execute(
            sa.select(RUNS.c.definition_resolved).where(RUNS.c.id == RUN)
        ).scalar_one()
    scoring = resolved[entrypoint.DEFINITION_KEY]
    assert scoring["test_slot"]["part_id"] == ids["test_set"]
    assert scoring["retention_slot"]["part_id"] == ids["retention_set"]


def test_a_run_recorded_before_the_fix_resolves_every_slot_at_run_time(world: Any) -> None:
    """Start -> source parts -> first evaluation lookup, for a record with no slots in it."""
    engine, ids, definition = world
    with session_for(engine) as session:
        resolved = dict(
            session.execute(
                sa.select(RUNS.c.definition_resolved).where(RUNS.c.id == RUN)
            ).scalar_one()
        )
        # The shape calib-lfm25-act-1024b recorded: a scoring block with no slots (and,
        # since 2026-12-21's validation rule, the expectations every such run must carry).
        resolved[entrypoint.DEFINITION_KEY] = {**EXPECTATIONS, "pack_retention_floor": 0.5}
        session.execute(
            sa.update(RUNS).where(RUNS.c.id == RUN).values(definition_resolved=resolved)
        )
        session.commit()

    with session_for(engine) as session:
        # Run start: the source's parts, through the shared resolver.
        parts = run_definition.resolve_run_parts(session, definition)
        block = run_driver.source_block(definition, {"parts": parts})
        assert block["parts"] == [{"kind": "corpus", "part_id": ids["corpus"]}]
        # First evaluation: F4's spec, with both evaluation slots and the floor.
        scoring, spec = _first_evaluation_spec(session)
    assert scoring["test_slot"]["part_id"] == ids["test_set"]
    assert scoring["retention_slot"]["part_id"] == ids["retention_set"]
    assert spec.test_set is not None and spec.retention_set is not None
    assert spec.test_set.reference.part_id == ids["test_set"]
    assert spec.retention_set.reference.part_id == ids["retention_set"]
    assert spec.floor.value == 0.5
