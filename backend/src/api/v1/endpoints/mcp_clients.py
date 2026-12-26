"""Connected clients (feature 023; ENH-015 FR-14 to FR-17, Q1, Q3): the operator's list of MCP
clients, Revoke, and the per-client key for a client that cannot connect itself.

**UI only** (BR-10, FR-17): every route refuses an agent ``403 mcp_clients_operator_only`` before
anything is read or written, and no MCP tool calls them. The UI/MCP parity guard records the two
writes as ``OPERATOR_ONLY`` (``tests/support/parity/records.py``, citing ENH-015 FR-17).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from api.agent_origin import Actor, get_actor
from api.deps import SessionDep
from core.errors import refuse
from schemas.answers_mcp_auth import (
    ClientKeyIssueAnswerDoc,
    ConnectedClientListAnswer,
    ConnectedClientRowDoc,
)
from services.mcp_auth import service

router = APIRouter(prefix="/mcp-clients", tags=["mcp-clients"])


def operator_only(actor: Annotated[Actor, Depends(get_actor)]) -> Actor:
    """``403 mcp_clients_operator_only`` for an agent (FR-17): an agent may read nothing about
    other clients and may never mint or revoke access."""
    if actor.origin == "agent":
        raise refuse(
            "mcp_clients_operator_only",
            "Connected clients are the operator's, in miForge's Connected clients page; an agent "
            "cannot list, revoke or issue them.",
            agent=actor.agent,
        )
    return actor


OperatorOnly = Annotated[Actor, Depends(operator_only)]


class IssueKey(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_name: str = Field(min_length=1, max_length=200)


@router.get(
    "",
    summary="Every connected MCP client, newest first (operator only)",
    responses={200: {"model": ConnectedClientListAnswer}},
)
def list_clients(session: SessionDep, actor: OperatorOnly) -> dict[str, Any]:
    return service.connected_clients(session)


@router.post(
    "/{client_id}/revoke",
    summary="Revoke one client: every token it holds stops at once (operator only)",
    responses={200: {"model": ConnectedClientRowDoc}},
)
def revoke_client(client_id: str, session: SessionDep, actor: OperatorOnly) -> dict[str, Any]:
    return service.revoke_client(session, client_id)


@router.post(
    "/keys",
    status_code=201,
    summary="Issue a per-client key for a client that cannot connect itself (shown once)",
    responses={201: {"model": ClientKeyIssueAnswerDoc}},
)
def issue_key(body: IssueKey, session: SessionDep, actor: OperatorOnly) -> Any:
    return JSONResponse(
        service.issue_key(session, body.client_name),
        status_code=201,
        headers={"Cache-Control": "no-store"},
    )
