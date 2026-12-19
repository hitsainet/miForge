"""``GET /api/v1/rerun-list`` - stored results computed before the ENH-018 corrections.

FR-028.29 (FTDD sections 5 and 6): the artifacts whose ``math_fix_version`` is null, each with the
rules R1-R8 that select it, the findings behind each rule, the reason and the action. CPU only,
read-only, no approval. The rules live in :mod:`services.rerun_list`; this route only pages them.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query

from api.deps import SessionDep
from schemas.answers_runs import RerunListAnswer
from services import rerun_list as rerun_service

router = APIRouter(prefix="/rerun-list", tags=["runs"])


@router.get(
    "",
    summary="Runs, checkpoints, adapters, merges and verdicts computed before ENH-018",
    responses={200: {"model": RerunListAnswer}},
)
def list_rerun_candidates(
    session: SessionDep,
    kind: Annotated[
        str | None,
        Query(description="run, checkpoint, adapter, merge or verdict; every kind when absent."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=rerun_service.MAX_LIMIT)] = rerun_service.DEFAULT_LIMIT,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> dict[str, Any]:
    """One page of the re-run list, with the per-rule counts over the whole list."""
    return rerun_service.rerun_list(session, kind=kind, limit=limit, cursor=cursor)
