"""Feature 026's routes: plan, request, list and read a fold (FTDD section 5; FTASKS 5.3).

- ``POST /folds/plan`` - every check, read now, with the lens fetched and verified (no write).
- ``POST /folds`` - an agent's request waits for the operator (``intervention_fold``); the
  validator is the plan, so a request that cannot fold is refused before anything is stored.
- ``GET /folds`` and ``GET /folds/{fold_id}`` - the ``mf_folds`` rows, bounded at 500.

- ``POST /folds/{fold_id}/phases/{phase}`` - one equivalence phase (FTASKS 4.x): the inference
  server's state is read first and the phase refused unless it is the phase's; then scored there.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from api.agent_origin import requires_approval_when_agent
from api.deps import SessionDep
from schemas.answers_common import gated_responses
from schemas.answers_folds import (
    FoldEquivalencePhaseAnswer,
    FoldListFoldsAnswer,
    FoldPlanFoldPlanAnswer,
    FoldReadFoldAnswer,
    FoldRequestFoldAnswer,
)
from services import approval_gates, folds_service
from services.folds_service import FoldRequest, PhaseRequest

router = APIRouter(prefix="/folds", tags=["folds"])


@router.post("/plan", responses={200: {"model": FoldPlanFoldPlanAnswer}})
def plan_fold(session: SessionDep, body: FoldRequest) -> dict[str, Any]:
    """The fold's plan: refusals by name, the foldability conditions, the lens check, and the
    equivalence phases a written fold must pass. Reads only."""
    return folds_service.plan(session, body)


@router.post("", responses={200: {"model": FoldRequestFoldAnswer}, **gated_responses()})
@requires_approval_when_agent(
    "intervention_fold",
    validate=approval_gates.validate_fold,
    summary=approval_gates.summarise_fold,
)
def request_fold(session: SessionDep, body: FoldRequest) -> dict[str, Any]:
    """Write the fold and its control (on the processor queue). The plan is run again here and
    again in the task (IC-1: the gate may have changed since the approval)."""
    folds_service.preflight(session, body)
    fold_id = folds_service.new_fold_id()
    task = folds_service.enqueue_fold({"fold_id": fold_id, **body.model_dump()})
    return {
        "status": "accepted",
        "fold_id": fold_id,
        "task_id": getattr(task, "id", None),
        "equivalence": "unproven",
    }


@router.get("", responses={200: {"model": FoldListFoldsAnswer}})
def list_folds(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=folds_service.LIST_LIMIT_MAX)] = 50,
    role: Annotated[Literal["fold", "control"] | None, Query()] = None,
    pack_id: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
) -> dict[str, Any]:
    """Every fold, newest first: ``written``, ``refused`` with its code, or ``interrupted``.
    ``pack_id`` keeps the pack folds made through that pack version (D-026-P1)."""
    rows = folds_service.listing(session, limit=limit, role=role, pack_id=pack_id)
    return {"folds": rows, "count": len(rows)}


@router.get("/{fold_id}", responses={200: {"model": FoldReadFoldAnswer}})
def read_fold(session: SessionDep, fold_id: str) -> dict[str, Any]:
    """One fold's row and its control's name."""
    return folds_service.read(session, fold_id)


@router.post("/{fold_id}/phases/{phase}", responses={200: {"model": FoldEquivalencePhaseAnswer}})
def run_equivalence_phase(
    session: SessionDep,
    fold_id: str,
    phase: Literal["floor", "reference", "candidate", "candidate_control", "non_vacuity"],
    body: PhaseRequest | None = None,
) -> dict[str, Any]:
    """Score one equivalence phase. Refused ``fold_phase_state_mismatch`` (nothing scored)
    unless the server's resident weights and active profiles are the phase's, and
    ``fold_phase_out_of_order`` before its predecessors. The last phase writes the report and
    sets the fold ``proven`` or ``failed``. Scores through the inference server; no miForge GPU."""
    return folds_service.run_phase(session, fold_id, phase, body)
