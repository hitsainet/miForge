"""A run's start-up phases, recorded as the worker passes through them (2026-12-26).

Between the worker taking a run and its first step a model loads, which on a large model
takes minutes, and until now the run page and ``forge_get_run`` showed nothing in that time:
``last_step`` null, no steps, a heartbeat. ``mf_runs.start_phases`` now carries each phase
with the time it began, in order, and ``GET /runs/{id}`` serves it as ``start_phases``.

Written on the run's session and committed, so a phase is visible to a reader while the
worker is still inside it (a session factory only when there is no session).
A failed write is logged and never fails the run: the phase list is a display of progress,
and the run's record of what happened is the run log and the step index.
"""

from __future__ import annotations

import logging
from typing import Any

import sqlalchemy as sa

from workers.run_record import RUNS, TERMINAL_STATES, utcnow

log = logging.getLogger(__name__)

#: The phases, in the order ``tasks.drive_run`` enters them.
VERIFYING_CHECKPOINT = "verifying_checkpoint"
LOADING_MODEL = "loading_model_and_tokenizer"
PREPARING_RUN_TYPE = "preparing_run_type"
BUILDING_OPTIMIZER = "building_optimizer"
TAKING_STEPS = "taking_steps"
PHASES: tuple[str, ...] = (
    VERIFYING_CHECKPOINT,
    LOADING_MODEL,
    PREPARING_RUN_TYPE,
    BUILDING_OPTIMIZER,
    TAKING_STEPS,
)


def record(run_id: str, phase: str, *, session: Any = None, session_scope: Any = None) -> None:
    """Append ``{"phase", "at"}`` to the run's ``start_phases``. Never raises.

    A terminal row is not touched (the heartbeat's rule): a late phase must not rewrite a
    finished run's record.
    """
    if session is None and session_scope is None:
        return
    entry = {"phase": phase, "at": utcnow().isoformat()}
    try:
        if session is not None:
            # THROUGH THE RUN'S OWN SESSION, and committed so a reader sees the phase while
            # the worker is inside it. Never a second connection to the row: the run's
            # session may hold an uncommitted write to it (attach's `bind_run`), and Postgres
            # has no lock timeout, so a second transaction would wait on this thread forever
            # (the 2026-10-17 hang `HotUpdateAcquired.bind_run` records).
            _append(session, run_id, entry)
            session.commit()
        else:
            with session_scope() as scoped:
                _append(scoped, run_id, entry)
    except Exception:  # a display of progress; the run goes on
        log.warning(
            "start phase not recorded",
            extra={"code": "start_phase_not_recorded", "run_id": run_id, "phase": phase},
            exc_info=True,
        )


def _append(session: Any, run_id: str, entry: dict[str, Any]) -> None:
    current = session.execute(
        sa.select(RUNS.c.start_phases).where(RUNS.c.id == run_id)
    ).scalar_one_or_none()
    phases = [*(current or []), entry]
    session.execute(
        sa.update(RUNS)
        .where(RUNS.c.id == run_id)
        .where(RUNS.c.status.notin_(tuple(TERMINAL_STATES)))
        .values(start_phases=phases)
    )
