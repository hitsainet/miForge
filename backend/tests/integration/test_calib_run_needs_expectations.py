"""An adapter run built from ``calib-lfm25-act-1024c``'s live record  (2026-12-21).

That run validated clean and failed at ``evaluate(0)``: its pack fills test and retention
slots, its scoring block is ``{}``, so there was no expectation to score either set with.
The evaluator skipped both and refused ``evaluation_set_unresolvable``. Operator decision
(option A): refuse ``evaluation_expectation_missing`` at validation and at run time, one
check, one code. With the expectations supplied, the run gets through launch and
``drive_recorded_run``'s first ``evaluate(0)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.config import reset_settings
from core.errors import Refusal
from packs.settings import reset_pack_settings
from providers import registry as provider_registry
from schemas.run_definition import RunDefinition
from services import run_definition, run_launch
from services.scoring import entrypoint
from tests.support import pack_fixtures as fx
from tests.support import signal_fixtures
from tests.support.db import migrated_engine, session_for
from training import run_driver, tasks
from training.signals.settings import reset_signal_settings

LIVE = json.loads(
    (Path(__file__).parents[1] / "support" / "fixtures" / "calib_lfm25_act_1024c.json").read_text()
)
RUN = "calib-lfm25-act-1024d"


def _budget(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"param_count": 1170340608, "gpu_uuid": None}


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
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
    pack = LIVE["pack"]
    with session_for(engine) as session:
        slots: dict[str, Any] = {}
        for element in pack["parts"]:
            kind, ext = element["kind"], element["external"]
            fx.import_external_part(
                session,
                parts_root=tmp_path / "parts",
                export_root=tmp_path / f"export-{kind}",
                origin=ext["source"],
                content_sha256=ext["content_sha256"],
                retrieved_at=ext["retrieved_at"],
                set_kind=kind,
            )
            slots[kind] = fx.external_slot(
                origin=ext["source"],
                content_sha256=ext["content_sha256"],
                retrieved_at=ext["retrieved_at"],
                floor=pack["retention_floor"] if kind == "retention_set" else None,
            )
        fx.commit(
            session,
            fx.definition(name=pack["pack_id"], version=pack["version"], domain=None, slots=slots),
        )
        session.commit()
    yield engine
    engine.dispose()
    reset_pack_settings()
    reset_settings()
    reset_signal_settings()


def _definition(scoring: dict[str, Any]) -> RunDefinition:
    return RunDefinition(**{**LIVE["submitted"], "run_id": RUN, "scoring": scoring})


def test_validation_refuses_the_live_definition_by_the_new_code(engine: Any) -> None:
    with session_for(engine) as session:
        outcome = run_definition.validate(_definition({}), session=session, budget=_budget)
    codes = [failure.code for failure in outcome.failures]
    assert codes == ["evaluation_expectation_missing"]


def test_the_run_time_check_refuses_by_the_same_code() -> None:
    with pytest.raises(Refusal) as caught:
        entrypoint.spec_from_definition(
            {
                "test_slot": {"part_id": "p"},
                "retention_slot": {"part_id": "q"},
                "pack_retention_floor": 0.05,
            },
            run_id=RUN,
            load_rows=lambda slot: pytest.fail("no set is loaded before the check"),
        )
    assert caught.value.code == "evaluation_expectation_missing"
    assert caught.value.details["kinds"] == ["test", "retention"]


def test_with_expectations_the_run_reaches_its_first_evaluation(
    engine: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = signal_fixtures.in_process_provider("a non-empty answer")
    monkeypatch.setattr(provider_registry, "get", lambda name: provider)
    first: list[dict[str, Any]] = []

    def drive_run(**kwargs: Any) -> tasks.RunResult:
        first.append(kwargs["evaluate"](0))  # loop.run's ctx.evaluate(0)
        return tasks.RunResult(
            run_id=kwargs["run_id"],
            steps_completed=0,
            last_step=0,
            acquisition={},
            trainer_states=[],
            checkpoints=[],
            stopped_because="step_count",
        )

    monkeypatch.setattr(tasks, "drive_run", drive_run)
    with session_for(engine) as session:
        run_launch.launch(
            _definition(LIVE["scoring_fix"]),
            session=session,
            enqueue=lambda run_id: None,
            log_root=tmp_path / "runs",
            budget=_budget,
        )
        session.commit()
        run_driver.drive_recorded_run(
            RUN, session=session, batch_source=object(), log_root=tmp_path / "runs"
        )
    (block,) = first
    assert block is not None
    # One score per set: the test set (no floor) and the retention set (the pack's 0.05).
    by_floor = {score["floor"]: score["set"] for score in block["scores"]}
    assert set(by_floor) == {None, 0.05}
    assert "c26bd3fea2abe9fd" in by_floor[None]
    assert "25ab219efe58f5b0" in by_floor[0.05]
