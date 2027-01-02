"""A run's start-up phases are recorded as the worker enters them (2026-12-26, debt item 8).

Before this, the run page and ``forge_get_run`` showed nothing between submit and step 1
while a model loaded. ``tasks.drive_run`` now records each phase in ``mf_runs.start_phases``
(``training.start_phases.record``) and ``GET /runs/{id}`` serves it as ``start_phases``.

The phases are read from the database **while the worker is inside them** (from the stubbed
acquisition and at the step-0 boundary), so a record written only at the end, or never,
fails. Mutation controls are recorded in the branch's report.
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa

from tests.integration.test_in_process_provider_wiring import (  # noqa: F401  (fixtures)
    RECORD,
    RUN,
    Model,
    drive,
    rig,
    unbound,
)
from tests.support.jobs import session_for
from training import start_phases, tasks
from training.acquisition.base import AcquiredModel
from workers.run_record import RUNS


def _phases(engine: Any) -> list[str]:
    with session_for(engine) as session:
        value = session.execute(sa.select(RUNS.c.start_phases).where(RUNS.c.id == RUN)).scalar_one()
    return [entry["phase"] for entry in value or []]


def test_the_loading_phase_is_readable_while_the_model_loads(
    rig, monkeypatch  # noqa: F811
) -> None:
    seen: list[list[str]] = []

    def acquire(spec: Any) -> AcquiredModel:
        seen.append(_phases(rig["engine"]))
        return AcquiredModel(Model(), None, RECORD)

    monkeypatch.setattr(tasks, "acquire_for_run", acquire)
    drive(rig)
    assert seen == [[start_phases.VERIFYING_CHECKPOINT, start_phases.LOADING_MODEL]]


def test_every_phase_is_recorded_in_order_with_its_time_before_step_one(rig) -> None:  # noqa: F811
    at_step_zero: list[list[str]] = []
    drive(
        rig,
        observer=lambda step: at_step_zero.append(_phases(rig["engine"])) if step == 0 else None,
    )
    assert at_step_zero == [list(start_phases.PHASES)]
    with session_for(rig["engine"]) as session:
        value = session.execute(sa.select(RUNS.c.start_phases).where(RUNS.c.id == RUN)).scalar_one()
    assert all(isinstance(entry["at"], str) and entry["at"] for entry in value)
    assert [e["at"] for e in value] == sorted(e["at"] for e in value)


def test_a_terminal_row_is_not_touched(rig) -> None:  # noqa: F811
    with session_for(rig["engine"]) as session:
        session.execute(
            sa.update(RUNS)
            .where(RUNS.c.id == RUN)
            .values(status="failed", finished_at=sa.func.current_timestamp())
        )
        session.commit()
        start_phases.record(RUN, start_phases.LOADING_MODEL, session=session)
    assert _phases(rig["engine"]) == []


def test_get_run_serves_the_phases(rig) -> None:  # noqa: F811
    """The REST answer (and so ``forge_get_run``, which proxies it) carries the column."""
    from api.v1.endpoints.runs import get_run

    with session_for(rig["engine"]) as session:
        assert get_run(RUN, session)["start_phases"] is None
        start_phases.record(RUN, start_phases.LOADING_MODEL, session=session)
        body = get_run(RUN, session)
    assert [e["phase"] for e in body["start_phases"]] == [start_phases.LOADING_MODEL]
