"""Purge: permanently delete ARCHIVED runs and parts  (operator decision 2026-10-20; 0023).

``POST /runs/purge/plan`` and ``/parts/purge/plan`` say, per item, what a purge would
remove (rows, files, bytes) and what blocks it, changing nothing. ``POST /runs/purge`` and
``/parts/purge`` purge a selection, **each item independently** - one blocked item never
stops the rest - and answer a result per item. ``POST /runs/{id}/purge`` and
``/parts/{id}/purge`` purge one and refuse with the status the refusal names (404 not found,
409 ``not_archived`` / ``purge_blocked``). ``GET /purges`` reads the append-only tombstones.
The rules are :mod:`services.purge.service`'s.

**Operator only, except the two single-item purges.** ``operator_only`` refuses any request that
carries ``X-Miforge-Agent`` with ``403 purge_operator_only`` on the previews, the batch purges
and the tombstone read: each is an ``OPERATOR_ONLY`` record of the UI/MCP parity guard
(``tests/support/parity/records.py``), driven with the agent header by
``tests/integration/parity/test_operator_only_driven.py``; the tombstone read stays in
``tests/support/mcp_ledger.py``'s ``ROUTE_EXEMPT``.

**The single-item purges are gated** (operator ruling ENH014-PW4-G2G3, 2026-11-30; D14: an
unrecoverable delete waits for the operator). An agent's ``POST /runs/{id}/purge`` or
``/parts/{id}/purge`` (``forge_purge``, kind ``run`` or ``part``) answers ``202`` with a pending
``purge`` approval and removes nothing; it is filed only when the purge would run (the same
refusals first). Approved, the server runs it once, and the tombstone names the agent. The
operator's own call runs at once, as before.

Its own module and its own include line, so deleting that line removes exactly these routes -
which ``test_purge.py``'s reachability test asserts.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from api.agent_origin import executing_actor, get_actor, requires_approval_when_agent
from api.deps import SessionDep
from core.errors import refuse
from schemas.answers_archive import (
    PurgeItemAnswer,
    PurgeListPurgesAnswer,
    PurgeManyAnswer,
    PurgePreviewAnswer,
)
from schemas.answers_common import gated_responses
from services import approval_gates
from services.purge import service


def operator_only(request: Request) -> None:
    """``403 purge_operator_only`` for any request that identifies as an agent."""
    actor = get_actor(request)
    if actor.origin == "agent":
        raise refuse(
            "purge_operator_only",
            "Permanent delete is the operator's alone, from miForge's own screens. Agents can "
            "archive and unarchive; they cannot purge, preview a purge or read the purge log.",
            agent=actor.agent,
        )


router = APIRouter(tags=["purge"])
#: Every route here but the two gated single-item purges.
OPERATOR_ONLY = [Depends(operator_only)]


def _purged_by() -> str:
    """Who the tombstone names: the agent whose approved request is executing, else the
    operator."""
    actor = executing_actor()
    return actor.agent if actor is not None and actor.agent else service.OPERATOR


def _executing_approval() -> str | None:
    """The approval this call executes, which names the item and must not block its own purge."""
    actor = executing_actor()
    return None if actor is None else actor.approval_id


class PurgeSelection(BaseModel):
    """A selection to preview or purge."""

    model_config = ConfigDict(extra="forbid")

    ids: list[str] = Field(min_length=1, max_length=service.MAX_BATCH)
    #: Why, in the operator's words. Kept on every tombstone of the batch.
    reason: str | None = Field(default=None, max_length=2000)


class PurgeOne(BaseModel):
    """The optional body of a single-item purge."""

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=2000)


# ================================================================================ runs


@router.post(
    "/runs/purge/plan",
    dependencies=OPERATOR_ONLY,
    summary="What purging these runs would remove or why not",
    responses={200: {"model": PurgePreviewAnswer}},
)
def preview_runs(body: PurgeSelection, session: SessionDep) -> dict[str, Any]:
    """Per run: rows, files and bytes a purge would remove, and every blocker. Changes nothing."""
    return {"kind": "run", "items": service.plan_runs(session, body.ids)}


@router.post(
    "/runs/purge",
    dependencies=OPERATOR_ONLY,
    summary="Permanently delete archived runs, each independently",
    responses={200: {"model": PurgeManyAnswer}},
)
def purge_runs(body: PurgeSelection, session: SessionDep) -> dict[str, Any]:
    """Purge each run on its own; a blocked run is reported and the rest proceed."""
    return service.purge_many(session, "run", body.ids, reason=body.reason)


@router.post(
    "/runs/{run_id}/purge",
    summary="Permanently delete one archived run",
    responses={200: {"model": PurgeItemAnswer}, **gated_responses()},
)
@requires_approval_when_agent(
    "purge",
    validate=approval_gates.validate_run_purge,
    summary=approval_gates.summarise_run_purge,
)
def purge_run(run_id: str, session: SessionDep, body: PurgeOne | None = None) -> dict[str, Any]:
    """Refused ``not_archived`` or ``purge_blocked`` (409) with every blocker named."""
    return service.purge_run(
        session,
        run_id,
        reason=None if body is None else body.reason,
        purged_by=_purged_by(),
        executing_approval=_executing_approval(),
    )


# =============================================================================== parts


@router.post(
    "/parts/purge/plan",
    dependencies=OPERATOR_ONLY,
    summary="What purging these parts would remove or why not",
    responses={200: {"model": PurgePreviewAnswer}},
)
def preview_parts(body: PurgeSelection, session: SessionDep) -> dict[str, Any]:
    """Per part: rows, files and bytes a purge would remove, and every blocker."""
    return {"kind": "part", "items": service.plan_parts(session, body.ids)}


@router.post(
    "/parts/purge",
    dependencies=OPERATOR_ONLY,
    summary="Permanently delete archived parts, each independently",
    responses={200: {"model": PurgeManyAnswer}},
)
def purge_parts(body: PurgeSelection, session: SessionDep) -> dict[str, Any]:
    """Purge each part on its own; a blocked part is reported and the rest proceed."""
    return service.purge_many(session, "part", body.ids, reason=body.reason)


@router.post(
    "/parts/{part_id}/purge",
    summary="Permanently delete one archived part",
    responses={200: {"model": PurgeItemAnswer}, **gated_responses()},
)
@requires_approval_when_agent(
    "purge",
    validate=approval_gates.validate_part_purge,
    summary=approval_gates.summarise_part_purge,
)
def purge_part(part_id: str, session: SessionDep, body: PurgeOne | None = None) -> dict[str, Any]:
    """Refused ``not_archived`` or ``purge_blocked`` (409) with every blocker named."""
    return service.purge_part(
        session,
        part_id,
        reason=None if body is None else body.reason,
        purged_by=_purged_by(),
        executing_approval=_executing_approval(),
    )


# ============================================================================ the log


@router.get(
    "/purges",
    dependencies=OPERATOR_ONLY,
    summary="The purge log: one tombstone per permanent delete",
    responses={200: {"model": PurgeListPurgesAnswer}},
)
def list_purges(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    """Newest first. Append-only: nothing in the API or the database can change a row."""
    items = service.list_tombstones(session, limit=limit)
    return {"items": items, "total": len(items)}
