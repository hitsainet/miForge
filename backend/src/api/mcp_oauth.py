"""The MCP authorization server's public routes (feature 023; suite ENH-015; contract
``mistudio.mcp-client-approval/v1`` ``constants.paths``, ``served_by: backend``).

Served at the backend's ROOT, never under ``/api``: the Ingress routes exactly these paths of each
MCP host to the backend (``gitops/pilot/mcp.yaml``), so the issuer is the MCP origin itself with
no path (P0 §4). On the UI hosts ``/`` goes to the frontend, so these are unreachable there.

Every rule is :mod:`services.mcp_auth.service`'s; this module translates HTTP. Which origin a
request belongs to comes from its ``Host`` through the configured table, never ``X-Forwarded-*``.
The source address shown to the operator and used by the rate limits comes from
:mod:`services.mcp_auth.source` (``CF-Connecting-IP`` only from the tunnel hop; else ``X-Real-IP``,
which the ingress sets from the connection it accepted, or the peer): display and limits only,
never an authorization input.
"""

from __future__ import annotations

import html
import json
import secrets
from typing import Any
from urllib.parse import parse_qs

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from api.deps import SessionDep
from schemas.answers_common import media_alternatives
from schemas.answers_mcp_auth import (
    AuthorizationServerMetadataAnswer,
    AuthorizePendingAnswerDoc,
    AuthorizeStatusAnswerDoc,
    RegistrationAnswerDoc,
    TokenAnswerDoc,
)
from services.mcp_auth import service
from services.mcp_auth.origins import OriginTable, parse
from services.mcp_auth.source import client_address

router = APIRouter(tags=["mcp-oauth"])

NO_STORE = {"Cache-Control": "no-store", "Pragma": "no-cache"}
FORM = "application/x-www-form-urlencoded"
APP_NAME = "miForge"


def origin_table() -> OriginTable:
    from core.config import get_settings

    return parse(get_settings().mcp_oauth_origins)


def origin_of(request: Request) -> str | None:
    """The OAuth origin this request arrived on (its ``Host`` through the table), or ``None``."""
    return origin_table().origin_for(request.headers.get("host"))


def source_of(request: Request) -> str:
    """The address shown to the operator and counted by the limits (display only)."""
    return client_address(request.client.host if request.client else None, request.headers)


def _error(exc: service.OAuthError) -> Response:
    if exc.redirect is not None:
        return RedirectResponse(exc.location(), status_code=302, headers=NO_STORE)
    headers = dict(NO_STORE)
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(exc.body(), status_code=exc.status, headers=headers)


def _query(request: Request) -> dict[str, list[str]]:
    return parse_qs(request.url.query, keep_blank_values=True)


@router.get(
    "/.well-known/oauth-authorization-server",
    summary="OAuth authorization server metadata (RFC 8414) for this MCP origin",
    responses={200: {"model": AuthorizationServerMetadataAnswer}},
)
def authorization_server_metadata(request: Request) -> Any:
    """Contract ``AuthorizationServerMetadata``: every URL names the origin the request came on."""
    origin = origin_of(request)
    if origin is None:
        return JSONResponse(
            {"error": "invalid_request", "error_description": "Not an OAuth origin of miForge."},
            status_code=404,
        )
    return {
        "issuer": origin,
        "authorization_endpoint": f"{origin}/authorize",
        "token_endpoint": f"{origin}/token",
        "registration_endpoint": f"{origin}/register",
        "revocation_endpoint": f"{origin}/revoke",
        "scopes_supported": [service.SCOPE],
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "token_endpoint_auth_methods_supported": ["none"],
        "revocation_endpoint_auth_methods_supported": ["none"],
        "code_challenge_methods_supported": ["S256"],
        "authorization_response_iss_parameter_supported": True,
        "client_id_metadata_document_supported": False,
    }


@router.post(
    "/register",
    status_code=201,
    summary="Register an MCP client (RFC 7591): a public client, never a secret",
    responses={201: {"model": RegistrationAnswerDoc}},
)
async def register(request: Request, session: SessionDep) -> Any:
    try:
        body = json.loads(await request.body() or b"null")
    except ValueError:
        body = None
    try:
        answer = service.register(
            session, body, source=source_of(request), user_agent=request.headers.get("user-agent")
        )
    except service.OAuthError as exc:
        return _error(exc)
    return JSONResponse(answer, status_code=201, headers=NO_STORE)


def _wants_json(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    return "application/json" in accept and "text/html" not in accept


@router.get(
    "/authorize",
    status_code=202,
    summary="Ask the operator to approve this client: files one approval and waits",
    responses={
        202: {"model": AuthorizePendingAnswerDoc},
        200: {
            "description": "The waiting page, for a browser",
            **media_alternatives(**{"text/html": "Accept: text/html (a browser)"}),
        },
    },
)
def authorize(request: Request, session: SessionDep) -> Any:
    """FR-6: never asks for an account or a password. A browser gets the waiting page (Q2 a); a
    client asking for JSON gets ``AuthorizePendingAnswer`` (202)."""
    try:
        filed = service.authorize(
            session,
            _query(request),
            origin=origin_of(request),
            source=source_of(request),
            user_agent=request.headers.get("user-agent"),
        )
    except service.OAuthError as exc:
        return _error(exc)
    if _wants_json(request):
        return JSONResponse(filed.pending_answer(), status_code=202, headers=NO_STORE)
    return _waiting_page(filed)


@router.get(
    "/authorize/status",
    summary="The waiting page's poll: has the operator decided?",
    responses={200: {"model": AuthorizeStatusAnswerDoc}},
)
def authorize_status(request: Request, session: SessionDep) -> Any:
    try:
        answer = service.status(session, _query(request).get("handle", [None])[0])
    except service.OAuthError as exc:
        return _error(exc)
    return JSONResponse(answer, headers=NO_STORE)


# Not in the OpenAPI document: it never answers 2xx (302 to the client, or 400), and the answer
# contract describes 2xx answers only.
@router.get("/authorize/continue", include_in_schema=False)
def authorize_continue(request: Request, session: SessionDep) -> Response:
    """FR-9: the redirect once decided: a one-time code after Approve, ``access_denied`` after
    Deny or expiry; a second continue mints nothing."""
    try:
        location = service.continue_request(
            session, _query(request).get("handle", [None])[0], origin=origin_of(request)
        )
    except service.OAuthError as exc:
        return _error(exc)
    return RedirectResponse(location, status_code=302, headers=NO_STORE)


async def _form(request: Request) -> dict[str, list[str]] | None:
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media != FORM:
        return None
    return parse_qs((await request.body()).decode("utf-8", "replace"), keep_blank_values=True)


@router.post(
    "/token",
    summary="Exchange a code, or rotate a refresh token (form body)",
    responses={200: {"model": TokenAnswerDoc}},
)
async def token(request: Request, session: SessionDep) -> Any:
    form = await _form(request)
    try:
        if form is None:
            raise service.OAuthError(
                "invalid_request", "The body must be application/x-www-form-urlencoded."
            )
        answer = service.token(session, form, origin=origin_of(request))
    except service.OAuthError as exc:
        return _error(exc)
    return JSONResponse(answer, headers=NO_STORE)


@router.post(
    "/revoke",
    summary="Revoke a token (RFC 7009): ends its whole grant; reveals nothing",
    response_class=Response,
    responses={200: {"description": "Revoked, or nothing to revoke: the same answer"}},
)
async def revoke(request: Request, session: SessionDep) -> Response:
    form = await _form(request)
    try:
        if form is None:
            raise service.OAuthError(
                "invalid_request", "The body must be application/x-www-form-urlencoded."
            )
        service.revoke(session, form)
    except service.OAuthError as exc:
        return _error(exc)
    return Response(status_code=200, headers=NO_STORE)


# ----------------------------------------------------------------------------- the waiting page

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waiting for approval - {app}</title>
<noscript><meta http-equiv="refresh" content="3;url={continue_url}"></noscript>
<style nonce="{nonce}">
body{{font-family:system-ui,sans-serif;margin:0;padding:24px 16px;background:#0f1115;color:#e6e6e6}}
main{{max-width:36rem;margin:0 auto}} h1{{font-size:1.25rem}} dt{{color:#9aa0a6;margin-top:.5rem}}
dd{{margin:0;word-break:break-all}} .warn{{color:#f0b429}} a{{color:#7cc4ff}}
@media (prefers-color-scheme: light){{body{{background:#fff;color:#111}} dt{{color:#555}}}}
</style></head><body><main>
<h1>{client} wants to use {app}'s tools</h1>
<p id="status" role="status">Waiting for approval in {app} &rarr; Approvals.</p>
<p>Open {app}'s <strong>Approvals</strong> page and approve or deny this request. This page
continues by itself once you decide. It expires at {expires}.</p>
<dl><dt>Client</dt><dd>{client}</dd><dt>Returns to</dt><dd>{redirect}</dd>{warning}
<dt>From</dt><dd>{source}</dd></dl>
</main>
<script nonce="{nonce}">
(function () {{
  var handle = {handle_json};
  var status = document.getElementById("status");
  function poll() {{
    fetch("/authorize/status?handle=" + encodeURIComponent(handle), {{cache: "no-store"}})
      .then(function (r) {{ return r.json(); }})
      .then(function (b) {{
        if (b.status === "approved" || b.status === "denied" || b.status === "expired") {{
          status.textContent = b.status === "approved" ? "Approved. Returning to the client." :
            "Not approved. Returning to the client.";
          window.location.assign("/authorize/continue?handle=" + encodeURIComponent(handle));
        }} else if (b.status === "completed") {{
          status.textContent = "Done. You can close this page.";
        }} else {{ setTimeout(poll, 2000); }}
      }})
      .catch(function () {{ setTimeout(poll, 4000); }});
  }}
  setTimeout(poll, 2000);
}})();
</script></body></html>
"""


def _waiting_page(filed: service.Filed) -> HTMLResponse:
    """Q2 (a): the request's details and a live status; never a token. Every value is escaped,
    and the page's own script and style run only by nonce."""
    nonce = secrets.token_urlsafe(16)
    warning = (
        ""
        if filed.redirect_is_loopback
        else '<dt class="warn">Warning</dt><dd class="warn">The client returns to an address '
        "that is not on the computer that asked.</dd>"
    )
    page = _PAGE.format(
        app=APP_NAME,
        nonce=nonce,
        client=html.escape(filed.client_name),
        redirect=html.escape(filed.redirect_uri),
        source=html.escape(filed.source),
        expires=html.escape(filed.expires_at.isoformat()),
        warning=warning,
        handle_json=json.dumps(filed.handle),
        continue_url=html.escape("/authorize/continue?handle=" + filed.handle, quote=True),
    )
    csp = (
        "default-src 'none'; connect-src 'self'; "
        f"script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    return HTMLResponse(
        page,
        status_code=200,
        headers={**NO_STORE, "Content-Security-Policy": csp, "Referrer-Policy": "no-referrer"},
    )
