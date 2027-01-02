"""miForge's MCP authorization server (feature 023; suite ENH-015, BRD-SUITE-MCPAUTH-001 D1-D10;
contract ``mistudio.mcp-client-approval/v1``).

Every rule here is the contract's; the routes (``api/mcp_oauth.py``, ``api/mcp_internal.py``,
``api/v1/endpoints/mcp_clients.py``) only translate HTTP. A refusal is an :class:`OAuthError`
carrying the contract's error code and status, and, once the client and its redirect address
are proven, whether it is redirected.

**The approval.** ``GET /authorize`` files one ``mcp_client_connect`` row in ``mf_approvals``
(:func:`authorize`). The operator decides it in the Approvals view through the existing decision
routes, whose ``refuse_agent`` line is the only gate (FR-8). Approving runs :func:`grant_request`
through ``approval_service.approve`` (registered in :func:`register`), which marks the request
approved and mints nothing; the code is minted when the waiting page continues
(:func:`continue_request`), so no code, token or verifier is ever in an approval row.

**Time** is :func:`now`, module-level so the conformance harness can move the clock (as
``approval_service.now``).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode, urlsplit

import sqlalchemy as sa
from sqlalchemy.orm import Session

from models.approval import Approval
from services.mcp_auth import tokens
from services.mcp_auth.origins import resource_matches, resource_of
from services.mcp_auth.tables import (
    AUTH_REQUESTS,
    CLIENTS,
    CODES,
    LEGACY_USES,
    STATE,
    TOKENS,
)

log = logging.getLogger(__name__)

APP_ID = "miforge"
ACTION = "mcp_client_connect"
SCOPE = "full"
#: Scope values a request may carry: ``offline_access`` is accepted and ignored (P0 finding 5).
ACCEPTED_SCOPES = frozenset({"full", "offline_access"})
FALLBACK_NAME = "Unnamed MCP client"

# contract constants.lifetimes
ACCESS_SECONDS = 3600
APPROVAL_PENDING_SECONDS = 600
CODE_SECONDS = 60
DENY_COOLDOWN_SECONDS = 600
LAST_USED_WRITE_SECONDS = 60
LEGACY_IN_USE_HORIZON_SECONDS = 2_592_000
REFRESH_IDLE_SECONDS = 7_776_000
UNUSED_REGISTRATION_PRUNE_SECONDS = 86_400
# contract constants.rate_limits
REGISTRATIONS_PER_SOURCE_PER_HOUR = 20
PENDING_APPROVALS_PER_SOURCE = 5
RETRY_AFTER_SECONDS = 3600

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
MAX_REDIRECT_URIS = 10
MAX_REDIRECT_LENGTH = 2000
MAX_STATE = 500
#: The executor key the approval row names (``api.agent_origin.EXECUTORS``).
GRANT_KEY = "services.mcp_auth.service.grant_request"


def now() -> datetime:
    """The current time, aware. Module-level so a test can move the clock."""
    return datetime.now(UTC)


def _aware(moment: datetime | None) -> datetime | None:
    if moment is None:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _iso(moment: datetime | None) -> str | None:
    aware = _aware(moment)
    return None if aware is None else aware.isoformat()


class OAuthError(Exception):
    """A refusal in the contract's words (``errors``): its code, HTTP status and whether it is
    redirected to the client's ``redirect_uri`` (only once the client and redirect are proven)."""

    def __init__(
        self,
        error: str,
        description: str,
        status: int = 400,
        *,
        redirect: str | None = None,
        state: str | None = None,
        issuer: str | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(description)
        self.error = error
        self.description = description
        self.status = status
        self.redirect = redirect
        self.state = state
        self.issuer = issuer
        self.retry_after = retry_after

    def body(self) -> dict[str, str]:
        return {"error": self.error, "error_description": self.description}

    def location(self) -> str:
        """The redirect for a redirected refusal (contract ``AuthorizationRedirectError``)."""
        assert self.redirect is not None and self.issuer is not None
        query: dict[str, str] = {"error": self.error, "error_description": self.description}
        if self.state is not None:
            query["state"] = self.state
        query["iss"] = self.issuer
        return with_query(self.redirect, query)


def with_query(uri: str, query: dict[str, str]) -> str:
    return uri + ("&" if "?" in uri else "?") + urlencode(query)


# ----------------------------------------------------------------------------- redirect rules


def _split(uri: str) -> Any:
    try:
        parts = urlsplit(uri)
        _ = parts.port  # raises on a malformed port
    except ValueError:
        return None
    return parts


def _host_of(netloc: str) -> str:
    """The host as written (``[::1]`` keeps its brackets), lower case, without the port."""
    if netloc.startswith("["):
        return netloc[: netloc.find("]") + 1].lower()
    return netloc.rsplit(":", 1)[0].lower() if ":" in netloc else netloc.lower()


def redirect_refusal(uri: Any) -> str | None:
    """Why a redirect address is refused (contract ``redirect_uri_rules``), or ``None``."""
    if not isinstance(uri, str) or not uri:
        return "a redirect address is not a non-empty string"
    if len(uri) > MAX_REDIRECT_LENGTH:
        return "a redirect address is longer than 2000 characters"
    if "#" in uri:
        return "a redirect address carries a fragment"
    if "*" in uri:
        return "a redirect address carries a wildcard"
    parts = _split(uri)
    if parts is None or not parts.netloc:
        return "a redirect address is not an absolute http or https address"
    if "@" in parts.netloc:
        return "a redirect address carries user information"
    scheme = parts.scheme.lower()
    host = _host_of(parts.netloc)
    if scheme == "http" and host in LOOPBACK_HOSTS:
        return None
    if scheme == "https" and host and host not in ("[",):
        return None
    if scheme == "http":
        return "an http redirect address must be a loopback address (127.0.0.1, localhost, [::1])"
    return "a redirect address must be https, or http on a loopback address"


def is_loopback(uri: str) -> bool:
    parts = _split(uri)
    return bool(
        parts is not None
        and parts.scheme.lower() == "http"
        and _host_of(parts.netloc) in LOOPBACK_HOSTS
    )


def redirect_matches(registered: str, presented: str) -> bool:
    """Exact match, except that a loopback host's port is ignored (RFC 8252 §7.3): the three
    loopback hosts are distinct, and scheme, path and query are compared as strings.

    The presented address must itself pass the registration rules (review 2026-12-01, R-1):
    ``http://localhost:1@evil.example/cb`` split at its last ``:`` read as host ``localhost``, so
    it matched a registered loopback address while a browser sends the code to evil.example."""
    if redirect_refusal(presented) is not None or redirect_refusal(registered) is not None:
        return False
    if registered == presented:
        return True
    if not (is_loopback(registered) and is_loopback(presented)):
        return False
    a, b = urlsplit(registered), urlsplit(presented)
    return (
        a.scheme.lower() == b.scheme.lower()
        and _host_of(a.netloc) == _host_of(b.netloc)
        and a.path == b.path
        and a.query == b.query
    )


# ----------------------------------------------------------------------------- registration


def _count_recent_registrations(session: Session, source: str, at: datetime) -> int:
    return int(
        session.execute(
            sa.select(sa.func.count())
            .select_from(CLIENTS)
            .where(
                CLIENTS.c.registered_from == source,
                CLIENTS.c.registered_at > at - timedelta(hours=1),
                CLIENTS.c.kind == "oauth",
            )
        ).scalar_one()
    )


def register(session: Session, body: Any, *, source: str, user_agent: str | None) -> dict[str, Any]:
    """DCR (RFC 7591; FR-4, FR-5): a public client with no secret, whatever it asked for."""
    if not isinstance(body, dict):
        raise OAuthError("invalid_client_metadata", "The body must be a JSON object.")
    uris = body.get("redirect_uris")
    if not isinstance(uris, list) or not uris:
        raise OAuthError("invalid_redirect_uri", "redirect_uris must be a non-empty list.")
    if len(uris) > MAX_REDIRECT_URIS:
        raise OAuthError("invalid_redirect_uri", "At most 10 redirect addresses.")
    for uri in uris:
        why = redirect_refusal(uri)
        if why is not None:
            raise OAuthError("invalid_redirect_uri", why[0].upper() + why[1:] + ".")
    grants = body.get("grant_types")
    if grants is not None and (
        not isinstance(grants, list)
        or "authorization_code" not in grants
        or not set(grants) <= {"authorization_code", "refresh_token"}
    ):
        raise OAuthError(
            "invalid_client_metadata",
            "grant_types must include authorization_code and nothing but refresh_token besides.",
        )
    responses = body.get("response_types")
    if responses is not None and (
        not isinstance(responses, list) or not responses or set(responses) != {"code"}
    ):
        raise OAuthError("invalid_client_metadata", 'response_types must be ["code"].')
    scope = body.get("scope")
    if scope is not None and (
        not isinstance(scope, str) or not set(scope.split()) <= ACCEPTED_SCOPES
    ):
        raise OAuthError("invalid_client_metadata", "The one scope is full.")
    name = body.get("client_name")
    if name is not None and (not isinstance(name, str) or len(name) > 200):
        raise OAuthError("invalid_client_metadata", "client_name is a string of at most 200.")
    at = now()
    if _count_recent_registrations(session, source, at) >= REGISTRATIONS_PER_SOURCE_PER_HOUR:
        raise OAuthError(
            "temporarily_unavailable",
            "Too many registrations from this address in the last hour; try again later.",
            429,
            retry_after=RETRY_AFTER_SECONDS,
        )
    client_id = tokens.new_client_id()
    name = (name or "").strip() or FALLBACK_NAME
    session.execute(
        CLIENTS.insert().values(
            id=client_id,
            kind="oauth",
            client_name=name,
            redirect_uris=list(uris),
            registered_at=at,
            registered_from=source[:100],
            user_agent=(user_agent or "")[:500] or None,
        )
    )
    session.commit()
    log.info("mcp client registered", extra={"code": "mcp_client_registered", "client": client_id})
    return {
        "client_id": client_id,
        "client_id_issued_at": int(at.timestamp()),
        "client_name": name,
        "redirect_uris": list(uris),
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": SCOPE,
    }


# ----------------------------------------------------------------------------- authorize


@dataclass
class Filed:
    """What ``GET /authorize`` filed: the waiting page's data (its handle is never stored)."""

    handle: str
    approval_id: str
    expires_at: datetime
    client_name: str
    redirect_uri: str
    redirect_is_loopback: bool
    source: str
    extra: dict[str, Any] = field(default_factory=dict)

    def pending_answer(self) -> dict[str, Any]:
        """Contract ``AuthorizePendingAnswer``."""
        return {
            "handle": self.handle,
            "approval_id": self.approval_id,
            "status": "pending",
            "expires_at": _iso(self.expires_at),
            "decide_in": APP_ID,
        }


def _client(session: Session, client_id: Any) -> Any:
    if not isinstance(client_id, str) or not client_id:
        return None
    return session.execute(sa.select(CLIENTS).where(CLIENTS.c.id == client_id)).first()


def _single(params: dict[str, list[str]], name: str) -> str | None:
    values = params.get(name)
    return None if not values else values[0]


def _in_cooldown(session: Session, client_id: str, at: datetime) -> bool:
    """A client whose connection the operator denied in the last 10 minutes (D10, FR-9)."""
    since = at - timedelta(seconds=DENY_COOLDOWN_SECONDS)
    row = session.execute(
        sa.select(sa.func.count())
        .select_from(
            AUTH_REQUESTS.join(
                Approval.__table__, Approval.__table__.c.id == AUTH_REQUESTS.c.approval_id
            )
        )
        .where(
            AUTH_REQUESTS.c.client_id == client_id,
            Approval.__table__.c.status == "rejected",
            Approval.__table__.c.decided_at > since,
        )
    ).scalar_one()
    return int(row) > 0


def _pending_from(session: Session, source: str, at: datetime) -> int:
    """This source's requests whose approval still waits (contract ``rate_limits``)."""
    approvals = Approval.__table__
    return int(
        session.execute(
            sa.select(sa.func.count())
            .select_from(
                AUTH_REQUESTS.join(approvals, approvals.c.id == AUTH_REQUESTS.c.approval_id)
            )
            .where(
                AUTH_REQUESTS.c.source == source,
                approvals.c.status == "pending",
                approvals.c.expires_at > at,
            )
        ).scalar_one()
    )


def authorize(
    session: Session,
    params: dict[str, list[str]],
    *,
    origin: str | None,
    source: str,
    user_agent: str | None,
) -> Filed:
    """FR-6: check every parameter, then file exactly one approval. Raises :class:`OAuthError`."""
    if origin is None:
        raise OAuthError("invalid_request", "This address is not an OAuth origin of miForge.")
    client_id = _single(params, "client_id")
    client = _client(session, client_id)
    if client is None or client.kind != "oauth":
        raise OAuthError("invalid_request", "client_id is missing or unknown.")
    redirect = _single(params, "redirect_uri")
    if redirect is None or not any(redirect_matches(r, redirect) for r in client.redirect_uris):
        raise OAuthError("invalid_request", "redirect_uri is missing or not registered.")
    # From here on, refusals are redirected to the proven address (RFC 6749 §4.1.2.1).
    state = _single(params, "state")
    state = state if state else None

    def refused(error: str, description: str) -> OAuthError:
        return OAuthError(error, description, 302, redirect=redirect, state=state, issuer=origin)

    # ENH015-REVOKED-REFUSE (contract rev 2): revocation is final for that client_id. Refused
    # before anything is filed, to the proven address, as access_denied.
    if client.revoked_at is not None:
        raise refused("access_denied", "This client was revoked; register a new one.")
    repeated = sorted(name for name, values in params.items() if len(values) > 1)
    if repeated:
        raise refused("invalid_request", f"A parameter is repeated: {', '.join(repeated)}.")
    if _single(params, "response_type") != "code":
        raise refused("unsupported_response_type", "response_type must be code.")
    challenge = _single(params, "code_challenge")
    if challenge is None or not tokens.CHALLENGE.fullmatch(challenge):
        raise refused("invalid_request", "code_challenge must be 43 base64url characters.")
    if _single(params, "code_challenge_method") != "S256":
        raise refused("invalid_request", "code_challenge_method must be S256.")
    if state is None or len(state) > MAX_STATE:
        raise refused("invalid_request", "state is required (at most 500 characters).")
    resource = _single(params, "resource")
    if resource is not None and not resource_matches(origin, resource):
        raise refused("invalid_target", "resource is not this server's.")
    scope = _single(params, "scope")
    if scope is not None and not set(scope.split()) <= ACCEPTED_SCOPES:
        raise refused("invalid_scope", "The one scope is full.")
    at = now()
    if _in_cooldown(session, client.id, at):
        raise refused("access_denied", "This client was denied recently; try again later.")
    if _pending_from(session, source, at) >= PENDING_APPROVALS_PER_SOURCE:
        raise refused(
            "temporarily_unavailable",
            "Too many connection requests from this address are waiting for the operator.",
        )
    return _file(session, client, redirect, challenge, state, origin, source, user_agent, at)


def _file(
    session: Session,
    client: Any,
    redirect: str,
    challenge: str,
    state: str,
    origin: str,
    source: str,
    user_agent: str | None,
    at: datetime,
) -> Filed:
    from services import approval_service

    request_id = f"mar_{uuid.uuid4().hex}"
    handle = tokens.new_handle()
    loopback = is_loopback(redirect)
    agent = (user_agent or "")[:500]
    summary = {
        "client_id": client.id,
        "client_name": client.client_name,
        "redirect_uri": redirect,
        "redirect_is_loopback": loopback,
        "warnings": [] if loopback else ["non_loopback_redirect"],
        "source_address": source,
        "user_agent": agent,
        "scope": SCOPE,
        "resource": resource_of(origin),
        "issuer": origin,
    }
    session.execute(
        AUTH_REQUESTS.insert().values(
            id=request_id,
            client_id=client.id,
            redirect_uri=redirect,
            code_challenge=challenge,
            state=state,
            origin=origin,
            resource=resource_of(origin),
            scope=SCOPE,
            source=source[:100],
            user_agent=agent or None,
            handle_hash=tokens.digest(handle),
            status="pending",
            created_at=at,
            expires_at=at + timedelta(seconds=APPROVAL_PENDING_SECONDS),
        )
    )
    # ---- THE FILING (FR-6). Removing this line files nothing: a NEGATIVE CONTROL. ----------
    approval = approval_service.create_pending(
        session,
        action=ACTION,
        executor_key=GRANT_KEY,
        payload={"request_id": request_id},
        requested_by=f"client:{client.id}"[:64],
        summary=summary,
        ttl=timedelta(seconds=APPROVAL_PENDING_SECONDS),
    )
    session.execute(
        AUTH_REQUESTS.update()
        .where(AUTH_REQUESTS.c.id == request_id)
        .values(approval_id=approval.id, expires_at=approval.expires_at)
    )
    session.commit()
    return Filed(
        handle=handle,
        approval_id=approval.id,
        expires_at=_aware(approval.expires_at) or at,
        client_name=client.client_name,
        redirect_uri=redirect,
        redirect_is_loopback=loopback,
        source=source,
    )


def grant_request(request_id: str, session: Session) -> dict[str, Any]:
    """The approval's executor (run once by ``approval_service.approve`` after the operator's
    Approve): the request becomes ``approved`` and its client approved. Mints nothing."""
    from api.agent_origin import executing_actor
    from core.errors import refuse

    at = now()
    row = session.execute(sa.select(AUTH_REQUESTS).where(AUTH_REQUESTS.c.id == request_id)).first()
    if row is None:
        raise refuse("mcp_auth_request_missing", "The connection request no longer exists.")
    claimed = session.execute(
        AUTH_REQUESTS.update()
        .where(
            AUTH_REQUESTS.c.id == request_id,
            AUTH_REQUESTS.c.status == "pending",
            AUTH_REQUESTS.c.expires_at > at,
        )
        .values(status="approved")
    )
    if int(getattr(claimed, "rowcount", 0) or 0) != 1:
        raise refuse(
            "mcp_auth_request_not_pending",
            "The connection request is no longer waiting; the client must ask again.",
        )
    actor = executing_actor()
    approval_id = actor.approval_id if actor is not None else None
    session.execute(
        CLIENTS.update()
        .where(CLIENTS.c.id == row.client_id)
        .values(
            approved_at=at,
            approved_by="operator",
            approval_id=approval_id,
            resource=row.resource,
        )
    )
    return {"request_id": request_id, "client_id": row.client_id}


def register_executor() -> None:
    """Register :func:`grant_request` as the ``mcp_client_connect`` executor (idempotent). Called
    when the router module is imported, so the live app always has it."""
    from api.agent_origin import register_executor as add

    add(GRANT_KEY, ACTION, grant_request, {"request_id": str})


# ----------------------------------------------------------------------------- the waiting page


def _request_by_handle(session: Session, handle: Any) -> Any:
    if not isinstance(handle, str) or not handle or len(handle) > 100:
        return None
    return session.execute(
        sa.select(AUTH_REQUESTS).where(AUTH_REQUESTS.c.handle_hash == tokens.digest(handle))
    ).first()


def _settle(session: Session, row: Any, at: datetime) -> str:
    """The request's status now, folding in the approval's outcome (and storing it)."""
    if row.status in ("completed", "denied", "expired"):
        return str(row.status)
    approval = session.get(Approval, row.approval_id) if row.approval_id else None
    status = str(row.status)
    late = (_aware(row.expires_at) or at) <= at
    if row.status == "pending":
        stored = None if approval is None else approval.status
        if stored == "rejected":
            status = "denied"
        elif stored in ("expired", "failed") or late:
            status = "expired"
    elif row.status == "approved" and late:
        # ENH015-LATE-FINISH (F-9): an approval is spent only within the request's window; a
        # continue after it is refused and mints no code, even though the operator approved.
        status = "expired"
    if status != row.status:
        session.execute(
            AUTH_REQUESTS.update()
            .where(AUTH_REQUESTS.c.id == row.id, AUTH_REQUESTS.c.status == row.status)
            .values(status=status)
        )
        session.commit()
    return status


def status(session: Session, handle: Any) -> dict[str, Any]:
    """Contract ``AuthorizeStatusAnswer`` for the waiting page's poll."""
    row = _request_by_handle(session, handle)
    if row is None:
        raise OAuthError("invalid_request", "Unknown handle.")
    return {
        "status": _settle(session, row, now()),
        "expires_at": _iso(row.expires_at),
        "decide_in": APP_ID,
    }


def continue_request(session: Session, handle: Any, *, origin: str | None) -> str:
    """The redirect once decided (FR-9): a one-time code after Approve, ``access_denied`` after
    Deny or expiry. A second continue mints no second code (``invalid_request``)."""
    row = _request_by_handle(session, handle)
    if row is None or origin is None or origin != row.origin:
        raise OAuthError("invalid_request", "Unknown handle.")
    at = now()
    settled = _settle(session, row, at)
    if settled in ("denied", "expired"):
        return OAuthError(
            "access_denied",
            (
                "The operator denied the connection."
                if settled == "denied"
                else "No decision in time."
            ),
            302,
            redirect=row.redirect_uri,
            state=row.state,
            issuer=row.origin,
        ).location()
    if settled == "pending":
        raise OAuthError("invalid_request", "The operator has not decided yet.")
    if settled == "completed":
        raise OAuthError("invalid_request", "The code for this request was already issued.")
    # approved: claim the request, then mint exactly one code.
    claimed = session.execute(
        AUTH_REQUESTS.update()
        .where(
            AUTH_REQUESTS.c.id == row.id,
            AUTH_REQUESTS.c.status == "approved",
            AUTH_REQUESTS.c.expires_at > at,
        )
        .values(status="completed")
    )
    if int(getattr(claimed, "rowcount", 0) or 0) != 1:
        session.rollback()
        raise OAuthError("invalid_request", "The code for this request was already issued.")
    code = tokens.mint("ac")
    session.execute(
        CODES.insert().values(
            code_hash=tokens.digest(code),
            request_id=row.id,
            client_id=row.client_id,
            redirect_uri=row.redirect_uri,
            code_challenge=row.code_challenge,
            resource=row.resource,
            scope=row.scope,
            expires_at=at + timedelta(seconds=CODE_SECONDS),
        )
    )
    session.commit()
    return with_query(row.redirect_uri, {"code": code, "state": row.state, "iss": row.origin})


# ----------------------------------------------------------------------------- tokens


def _token_answer(access: str, refresh: str) -> dict[str, Any]:
    return {
        "access_token": access,
        "token_type": "Bearer",
        "expires_in": ACCESS_SECONDS,
        "refresh_token": refresh,
        "scope": SCOPE,
    }


def _issue(
    session: Session,
    client_id: str,
    resource: str,
    at: datetime,
    *,
    grant_id: str | None = None,
    rotated_from: str | None = None,
    code_hash: str | None = None,
) -> dict[str, Any]:
    access, refresh = tokens.mint("at"), tokens.mint("rt")
    session.execute(
        TOKENS.insert().values(
            id=f"mct_{uuid.uuid4().hex}",
            kind="oauth",
            client_id=client_id,
            grant_id=grant_id or f"mcg_{uuid.uuid4().hex}",
            access_hash=tokens.digest(access),
            refresh_hash=tokens.digest(refresh),
            code_hash=code_hash,
            resource=resource,
            scope=SCOPE,
            issued_at=at,
            access_expires_at=at + timedelta(seconds=ACCESS_SECONDS),
            refresh_expires_at=at + timedelta(seconds=REFRESH_IDLE_SECONDS),
            rotated_from=rotated_from,
        )
    )
    return _token_answer(access, refresh)


def _revoke_client(session: Session, client_id: str, reason: str, by: str, at: datetime) -> None:
    session.execute(
        TOKENS.update()
        .where(TOKENS.c.client_id == client_id, TOKENS.c.revoked_at.is_(None))
        .values(revoked_at=at)
    )
    session.execute(
        CLIENTS.update()
        .where(CLIENTS.c.id == client_id, CLIENTS.c.revoked_at.is_(None))
        .values(revoked_at=at, revoked_by=by, revoked_reason=reason)
    )


def _form_value(form: dict[str, list[str]], name: str) -> str | None:
    values = form.get(name)
    return None if not values else values[0]


def token(session: Session, form: dict[str, list[str]], *, origin: str | None) -> dict[str, Any]:
    """``POST /token`` (FR-10, FR-11). ``form`` is the parsed form body, values as lists."""
    repeated = sorted(name for name, values in form.items() if len(values) > 1)
    if repeated:
        raise OAuthError("invalid_request", f"A parameter is repeated: {', '.join(repeated)}.")
    grant = _form_value(form, "grant_type")
    if grant is None:
        raise OAuthError("invalid_request", "grant_type is required.")
    if grant not in ("authorization_code", "refresh_token"):
        raise OAuthError("unsupported_grant_type", "authorization_code or refresh_token only.")
    # A revoked client is still a known client: its revoked tokens answer invalid_grant (the
    # contract's cases code-single-use and refresh-reuse-revokes-client).
    client = _client(session, _form_value(form, "client_id"))
    if client is None or client.kind != "oauth":
        raise OAuthError("invalid_client", "client_id is missing or unknown.", 401)
    if origin is None:
        raise OAuthError("invalid_request", "This address is not an OAuth origin of miForge.")
    resource = _form_value(form, "resource")
    if resource is not None and not resource_matches(origin, resource):
        raise OAuthError("invalid_target", "resource is not this server's.")
    if grant == "authorization_code":
        return _exchange_code(session, form, client, origin)
    return _refresh(session, form, client, origin)


def _exchange_code(
    session: Session, form: dict[str, list[str]], client: Any, origin: str
) -> dict[str, Any]:
    code = _form_value(form, "code")
    redirect = _form_value(form, "redirect_uri")
    verifier = _form_value(form, "code_verifier")
    if code is None or redirect is None or verifier is None:
        raise OAuthError("invalid_request", "code, redirect_uri and code_verifier are required.")
    # RFC 7636 §4.1: the format is checked before any comparison.
    if not tokens.VERIFIER.fullmatch(verifier):
        raise OAuthError("invalid_request", "code_verifier must be 43-128 unreserved characters.")
    at = now()
    code_hash = tokens.digest(code)
    row = session.execute(sa.select(CODES).where(CODES.c.code_hash == code_hash)).first()
    if row is None:
        raise OAuthError("invalid_grant", "The code is unknown.")
    if row.used_at is not None:
        # OAuth 2.1 §4.1.3: a code used twice revokes what it issued (P0 finding 7).
        _revoke_client(session, row.client_id, "authorization_code_reuse", "miforge", at)
        session.commit()
        log.warning(
            "authorization code reused; its client revoked",
            extra={"code": "mcp_code_reuse", "client": row.client_id},
        )
        raise OAuthError("invalid_grant", "The code was already used.")
    if (_aware(row.expires_at) or at) <= at:
        raise OAuthError("invalid_grant", "The code expired.")
    if row.client_id != client.id:
        raise OAuthError("invalid_grant", "The code was issued to another client.")
    if client.revoked_at is not None:
        raise OAuthError("invalid_grant", "The client was revoked; it must connect again.")
    if row.redirect_uri != redirect:
        raise OAuthError("invalid_grant", "redirect_uri is not the one the code was issued for.")
    if row.resource != resource_of(origin):
        raise OAuthError("invalid_grant", "The code was issued for another origin.")
    # ---- PKCE (RFC 7636 §4.6). Removing this check is a NEGATIVE CONTROL. -----------------
    if not tokens.same(tokens.s256(verifier), row.code_challenge):
        raise OAuthError("invalid_grant", "The code verifier does not match.")
    claimed = session.execute(
        CODES.update()
        .where(CODES.c.code_hash == code_hash, CODES.c.used_at.is_(None))
        .values(used_at=at)
    )
    if int(getattr(claimed, "rowcount", 0) or 0) != 1:
        session.rollback()
        raise OAuthError("invalid_grant", "The code was already used.")
    answer = _issue(session, client.id, row.resource, at, code_hash=code_hash)
    session.commit()
    return answer


def _refresh(
    session: Session, form: dict[str, list[str]], client: Any, origin: str
) -> dict[str, Any]:
    presented = _form_value(form, "refresh_token")
    if presented is None:
        raise OAuthError("invalid_request", "refresh_token is required.")
    scope = _form_value(form, "scope")
    if scope is not None and not set(scope.split()) <= ACCEPTED_SCOPES:
        raise OAuthError("invalid_scope", "The one scope is full.")
    at = now()
    row = session.execute(
        sa.select(TOKENS).where(TOKENS.c.refresh_hash == tokens.digest(presented))
    ).first()
    if row is None or row.client_id != client.id:
        raise OAuthError("invalid_grant", "The refresh token is unknown.")
    if row.revoked_at is not None or client.revoked_at is not None:
        raise OAuthError("invalid_grant", "The refresh token was revoked.")
    if row.rotated_at is not None:
        # ---- REUSE (FR-11). Removing this revocation is a NEGATIVE CONTROL. ---------------
        _revoke_client(session, client.id, "refresh_token_reuse", "miforge", at)
        session.commit()
        log.warning(
            "refresh token reused; its client revoked",
            extra={"code": "mcp_refresh_reuse", "client": client.id},
        )
        raise OAuthError("invalid_grant", "The refresh token was already used.")
    if (_aware(row.refresh_expires_at) or at) <= at:
        raise OAuthError("invalid_grant", "The refresh token expired unused.")
    if row.resource != resource_of(origin):
        raise OAuthError("invalid_grant", "The refresh token belongs to another origin.")
    claimed = session.execute(
        TOKENS.update()
        .where(TOKENS.c.id == row.id, TOKENS.c.rotated_at.is_(None), TOKENS.c.revoked_at.is_(None))
        .values(rotated_at=at)
    )
    if int(getattr(claimed, "rowcount", 0) or 0) != 1:
        session.rollback()
        raise OAuthError("invalid_grant", "The refresh token was already used.")
    answer = _issue(
        session, client.id, row.resource, at, grant_id=row.grant_id, rotated_from=row.id
    )
    session.commit()
    return answer


def revoke(session: Session, form: dict[str, list[str]]) -> None:
    """``POST /revoke`` (RFC 7009; FR-13): ends the presented token's whole grant. Unknown and
    another client's tokens change nothing and answer the same."""
    presented = _form_value(form, "token")
    client_id = _form_value(form, "client_id")
    if presented is None or client_id is None:
        raise OAuthError("invalid_request", "token and client_id are required.")
    client = _client(session, client_id)
    if client is None:
        raise OAuthError("invalid_client", "client_id is unknown.", 401)
    hashed = tokens.digest(presented)
    row = session.execute(
        sa.select(TOKENS).where(
            sa.or_(TOKENS.c.access_hash == hashed, TOKENS.c.refresh_hash == hashed)
        )
    ).first()
    if row is None or row.client_id != client.id:
        return
    session.execute(
        TOKENS.update()
        .where(TOKENS.c.grant_id == row.grant_id, TOKENS.c.revoked_at.is_(None))
        .values(revoked_at=now())
    )
    session.commit()


# ----------------------------------------------------------------------------- introspection


def introspect(
    session: Session,
    token_sha256: str,
    *,
    resource: str | None,
    source: str | None,
    user_agent: str | None,
) -> dict[str, Any]:
    """Contract ``IntrospectionAnswer`` for the MCP pod (no positive cache: FR-15). An access
    token is live only for its own resource; a key on every origin of this app."""
    at = now()
    row = session.execute(sa.select(TOKENS).where(TOKENS.c.access_hash == token_sha256)).first()
    if row is None or row.revoked_at is not None:
        return {"active": False}
    client = _client(session, row.client_id)
    if client is None or client.revoked_at is not None:
        return {"active": False}
    if row.kind == "oauth":
        expires = _aware(row.access_expires_at)
        if expires is None or expires <= at or resource is None or row.resource != resource:
            return {"active": False}
    _touch(session, row, client, at, source, user_agent)
    answer: dict[str, Any] = {
        "active": True,
        "client_id": row.client_id,
        "kind": "access_token" if row.kind == "oauth" else "client_key",
        "resource": row.resource,
        "scope": SCOPE,
    }
    if row.access_expires_at is not None:
        answer["exp"] = int((_aware(row.access_expires_at) or at).timestamp())
    return answer


def _touch(
    session: Session, row: Any, client: Any, at: datetime, source: str | None, agent: str | None
) -> None:
    """Last used, at most once a minute per token (FPRD §8)."""
    last = _aware(row.last_used_at)
    if last is not None and (at - last).total_seconds() < LAST_USED_WRITE_SECONDS:
        return
    session.execute(TOKENS.update().where(TOKENS.c.id == row.id).values(last_used_at=at))
    session.execute(
        CLIENTS.update()
        .where(CLIENTS.c.id == client.id)
        .values(
            last_used_at=at,
            last_source=(source or "")[:100] or None,
            last_user_agent=(agent or "")[:500] or None,
        )
    )
    session.commit()


# ----------------------------------------------------------------------------- connected clients


def _row(client: Any) -> dict[str, Any]:
    """Contract ``ConnectedClientRow``: no token, key, hash or ``state``."""
    return {
        "client_id": client.id,
        "client_name": client.client_name,
        "kind": client.kind,
        "redirect_uris": list(client.redirect_uris or []),
        "resource": client.resource,
        "approved_by": client.approved_by or "operator",
        "approved_at": _iso(client.approved_at or client.registered_at),
        "last_used_at": _iso(client.last_used_at),
        "last_source_address": client.last_source,
        "last_user_agent": client.last_user_agent,
        "status": "revoked" if client.revoked_at is not None else "active",
        "revoked_at": _iso(client.revoked_at),
        "revoked_by": client.revoked_by,
        "revoked_reason": client.revoked_reason,
    }


def connected_clients(session: Session) -> dict[str, Any]:
    """FR-14: every approved client and every key, newest first."""
    rows = session.execute(
        sa.select(CLIENTS)
        .where(CLIENTS.c.approved_at.is_not(None))
        .order_by(CLIENTS.c.approved_at.desc())
    ).all()
    clients = [_row(r) for r in rows]
    return {"clients": clients, "count": len(clients)}


def revoke_client(session: Session, client_id: str, by: str = "operator") -> dict[str, Any]:
    """FR-15: every token of the client ends at once; the row stays as the record."""
    from core.errors import refuse

    client = _client(session, client_id)
    if client is None or client.approved_at is None:
        raise refuse(
            "mcp_client_not_found", f"No connected client {client_id!r}.", client=client_id
        )
    # ---- THE REVOKE (FR-15). Removing this call is a NEGATIVE CONTROL. ---------------------
    _revoke_client(session, client.id, "operator", by, now())
    session.commit()
    log.info("mcp client revoked", extra={"code": "mcp_client_revoked", "client": client.id})
    return _row(_client(session, client.id))


def issue_key(session: Session, client_name: Any, by: str = "operator") -> dict[str, Any]:
    """FR-16 (D8, Q3): a per-client key, shown once in this answer; stored as its SHA-256."""
    from core.errors import refuse

    if not isinstance(client_name, str) or not client_name.strip() or len(client_name) > 200:
        raise refuse(
            "mcp_client_name_invalid", "Name the client (1 to 200 characters).", field="client_name"
        )
    at = now()
    client_id = tokens.new_client_id()
    key = tokens.mint("ck")
    session.execute(
        CLIENTS.insert().values(
            id=client_id,
            kind="key",
            client_name=client_name.strip(),
            redirect_uris=[],
            registered_at=at,
            registered_from="operator",
            approved_at=at,
            approved_by=by,
        )
    )
    session.execute(
        TOKENS.insert().values(
            id=f"mct_{uuid.uuid4().hex}",
            kind="key",
            client_id=client_id,
            grant_id=f"mcg_{uuid.uuid4().hex}",
            access_hash=tokens.digest(key),
            refresh_hash=None,
            resource=None,
            scope=SCOPE,
            issued_at=at,
            access_expires_at=None,
            refresh_expires_at=None,
        )
    )
    session.commit()
    log.info("mcp client key issued", extra={"code": "mcp_client_key_issued", "client": client_id})
    return {
        "client_id": client_id,
        "client_name": client_name.strip(),
        "kind": "key",
        "key": key,
        "shown_once": True,
    }


# ----------------------------------------------------------------------------- the approval view


#: ``mf_approvals.status`` -> contract ``ClientConnectionApproval.status``.
APPROVAL_STATUS = {
    "pending": "pending",
    "executing": "approved",
    "executed": "approved",
    "rejected": "denied",
    "expired": "expired",
    "failed": "expired",
}


def connection_approval(answer: dict[str, Any]) -> dict[str, Any]:
    """Contract ``ClientConnectionApproval`` from one approval as the Approvals view reads it
    (``GET /api/v1/approvals/{id}``): the summary the filing stored, plus the row's facts."""
    summary = dict(answer.get("summary") or {})
    status = answer.get("approval", {}).get("status") or answer.get("status")
    return {
        **summary,
        "approval_id": answer["approval_id"],
        "action": answer["action"],
        "status": APPROVAL_STATUS.get(str(status), str(status)),
        "requested_at": answer["created_at"],
        "expires_at": answer["expires_at"],
        "decided_by": answer.get("decided_by"),
        "decided_at": answer.get("decided_at"),
    }


# ----------------------------------------------------------------------------- legacy token


def record_legacy_uses(session: Session, uses: Any) -> int:
    """The MCP pod's pushed counts (FR-18): ``[{source_address, user_agent, count, first_used_at,
    last_used_at}]``. Never the token. Returns the uses added."""
    from core.errors import refuse

    if not isinstance(uses, list) or len(uses) > 500:
        raise refuse("validation_failed", "uses is a list of at most 500 entries.")
    added = 0
    for use in uses:
        if not isinstance(use, dict):
            raise refuse("validation_failed", "Each use is an object.")
        source = str(use.get("source_address") or "unknown")[:100]
        agent = str(use.get("user_agent") or "")[:500]
        count = use.get("count")
        if not isinstance(count, int) or count < 1:
            raise refuse("validation_failed", "count is a positive integer.")
        first = _parse_time(use.get("first_used_at"))
        last = _parse_time(use.get("last_used_at"))
        key = (LEGACY_USES.c.source == source) & (LEGACY_USES.c.user_agent == agent)
        row = session.execute(sa.select(LEGACY_USES).where(key)).first()
        if row is None:
            session.execute(
                LEGACY_USES.insert().values(
                    source=source,
                    user_agent=agent,
                    count=count,
                    first_used_at=first,
                    last_used_at=last,
                )
            )
        else:
            session.execute(
                LEGACY_USES.update()
                .where(key)
                .values(
                    count=LEGACY_USES.c.count + count,
                    last_used_at=max(_aware(row.last_used_at) or last, last),
                )
            )
        added += count
    session.commit()
    return added


def _parse_time(value: Any) -> datetime:
    from core.errors import refuse

    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise refuse("validation_failed", "A time is ISO 8601 with an offset.") from exc
    return _aware(moment) or now()


def legacy_health(
    session: Session, *, accepted: bool, window_ends_on: str | None
) -> dict[str, Any]:
    """Contract ``LegacyMcpTokenHealth``, read by the MCP pod's ``/health``."""
    at = now()
    rows = session.execute(sa.select(LEGACY_USES).order_by(LEGACY_USES.c.last_used_at.desc())).all()
    since = session.execute(sa.select(STATE.c.legacy_counting_since)).scalar()
    last = _aware(rows[0].last_used_at) if rows else None
    return {
        "accepted": accepted,
        "in_use": bool(
            last is not None and (at - last).total_seconds() <= LEGACY_IN_USE_HORIZON_SECONDS
        ),
        "count": int(sum(int(r._mapping["count"]) for r in rows)),
        "counting_since": _iso(since) or _iso(at),
        "last_used_at": _iso(last),
        "window_ends_on": window_ends_on,
        "sources": [
            {
                "source_address": r.source,
                "user_agent": r.user_agent,
                "count": int(r._mapping["count"]),
                "first_used_at": _iso(r.first_used_at),
                "last_used_at": _iso(r.last_used_at),
            }
            for r in rows[:50]
        ],
    }


# ----------------------------------------------------------------------------- pruning


def prune(session: Session) -> dict[str, Any]:
    """FR-5 and FPRD §5: delete registrations never approved after 24 hours, with their
    requests and codes; expired codes; token rows dead for a day. Approved clients stay (the
    record), revoked ones included. Returns what it deleted."""
    at = now()
    stale = [
        r.id
        for r in session.execute(
            sa.select(CLIENTS.c.id).where(
                CLIENTS.c.kind == "oauth",
                CLIENTS.c.approved_at.is_(None),
                CLIENTS.c.registered_at
                <= at - timedelta(seconds=UNUSED_REGISTRATION_PRUNE_SECONDS),
            )
        ).all()
    ]
    if stale:
        requests = sa.select(AUTH_REQUESTS.c.id).where(AUTH_REQUESTS.c.client_id.in_(stale))
        session.execute(CODES.delete().where(CODES.c.request_id.in_(requests)))
        session.execute(TOKENS.delete().where(TOKENS.c.client_id.in_(stale)))
        session.execute(AUTH_REQUESTS.delete().where(AUTH_REQUESTS.c.client_id.in_(stale)))
        session.execute(CLIENTS.delete().where(CLIENTS.c.id.in_(stale)))
    day = at - timedelta(days=1)
    codes = session.execute(CODES.delete().where(CODES.c.expires_at <= day))
    dead = session.execute(
        TOKENS.delete().where(
            TOKENS.c.kind == "oauth",
            sa.or_(
                TOKENS.c.revoked_at <= day,
                TOKENS.c.refresh_expires_at <= day,
            ),
        )
    )
    session.commit()
    result = {
        "clients": sorted(stale),
        "codes": int(getattr(codes, "rowcount", 0) or 0),
        "tokens": int(getattr(dead, "rowcount", 0) or 0),
    }
    log.info("mcp auth pruned", extra={"code": "mcp_auth_pruned", **result})
    return result
