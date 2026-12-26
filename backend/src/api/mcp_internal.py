"""The MCP pod's backend routes (feature 023; contract ``IntrospectionAnswer``,
``LegacyMcpTokenHealth``): the token check on every MCP request and the legacy-token counts.

At ``/internal/mcp-auth/*``, a path **no Ingress routes** (``tests/unit/test_mcp_oauth_ingress.py``
pins it): only the MCP pod reaches it, over the cluster network. The MCP pod has no database
(FR-012.3), so it asks here on each request it cannot decide alone, with **no positive cache**:
a revoke is effective on the next call (FR-15). It sends the token's SHA-256, never the token.
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from api.deps import SessionDep
from schemas.answers_mcp_auth import (
    IntrospectionAnswerDoc,
    LegacyMcpTokenHealthDoc,
    LegacyUsesAnswer,
)
from services.mcp_auth import service

router = APIRouter(prefix="/internal/mcp-auth", tags=["mcp-oauth"])

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class IntrospectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token_sha256: str = Field(min_length=64, max_length=64)
    resource: str | None = Field(default=None, max_length=300)
    source_address: str | None = Field(default=None, max_length=100)
    user_agent: str | None = Field(default=None, max_length=500)


@router.post(
    "/introspect",
    summary="The MCP pod's token check (RFC 7662 subset); no Ingress routes it",
    responses={200: {"model": IntrospectionAnswerDoc}},
)
def introspect(body: IntrospectBody, session: SessionDep) -> dict[str, Any]:
    if not _SHA256.fullmatch(body.token_sha256):
        return {"active": False}
    return service.introspect(
        session,
        body.token_sha256,
        resource=body.resource,
        source=body.source_address,
        user_agent=body.user_agent,
    )


class LegacyUsesBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uses: list[dict[str, Any]] = Field(max_length=500)


@router.post(
    "/legacy-uses",
    summary="The MCP pod's legacy-token uses, counted per source and user agent (FR-18)",
    responses={200: {"model": LegacyUsesAnswer}},
)
def legacy_uses(body: LegacyUsesBody, session: SessionDep) -> dict[str, Any]:
    return {"added": service.record_legacy_uses(session, body.uses)}


@router.get(
    "/legacy",
    summary="The legacy-token block the MCP pod's /health serves (FR-18)",
    responses={200: {"model": LegacyMcpTokenHealthDoc}},
)
def legacy(
    request: Request,
    session: SessionDep,
    accepted: bool = Query(default=True),
    window_ends_on: str | None = Query(default=None, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
) -> dict[str, Any]:
    return service.legacy_health(session, accepted=accepted, window_ends_on=window_ends_on)
