"""The MCP pod's half of client approval (feature 023; suite ENH-015; contract
``mistudio.mcp-client-approval/v1``): the protected-resource metadata, the ``401`` that names it,
the token check, and the legacy token's counts.

**The pod has no database** (FR-012.3; ``test_mcp_manifest_isolation.py``). It asks the backend:

- every MCP request that carries a possible credential (``mfg_at_…`` or ``mfg_ck_…``) is checked
  at ``POST {MIFORGE_API_URL}/internal/mcp-auth/introspect`` with the token's SHA-256 (never the
  token), a path no Ingress routes. **No positive cache**: a revoke is effective on the next call
  (FR-15);
- each use of the static ``MCP_AUTH_TOKEN`` (D5's window) is counted here and pushed to
  ``/internal/mcp-auth/legacy-uses`` (as miWorkbench's ``legacy_names_push`` does), so a restart
  loses no count; ``/health`` pushes what is pending, then serves the backend's
  ``LegacyMcpTokenHealth`` (FR-18).

**The origin** comes from the request's ``Host`` through ``MCP_OAUTH_ORIGINS`` (the backend reads
the same variable; this module carries its own parser because the pod does not import the backend,
and ``tests/unit/mcp/test_oauth_origins.py`` holds the two to the same answers). A ``Host`` the
table does not map is not an OAuth origin: its ``401`` names no metadata
(``Bearer realm="miforge"``), and the legacy token and per-client keys still work there.
Nothing is derived from ``X-Forwarded-*``.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .client_source import client_address

logger = logging.getLogger(__name__)

APP_ID = "miforge"
SCOPE = "full"
PRM_PATH = "/.well-known/oauth-protected-resource/mcp"
PRM_ALIAS = "/.well-known/oauth-protected-resource"
#: Paths the pod answers without a credential.
OPEN_PATHS = frozenset({"/health", PRM_PATH, PRM_ALIAS})
#: A bearer value that might be a live credential of miForge: an access token or a key.
CANDIDATE = re.compile(r"^mfg_(at|ck)_[A-Za-z0-9_-]{43}$")
ORIGIN_PATTERN = re.compile(
    r"^(https://[a-z0-9.-]+(:[0-9]{1,5})?|http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]{1,5})?)$"
)


class OriginTableError(ValueError):
    """``MCP_OAUTH_ORIGINS`` is not usable: the server refuses to start."""


def parse_origins(raw: str) -> dict[str, str]:
    """``{"https://origin": ["host", ...]}`` -> ``{host: origin}``; the backend's rule
    (``services.mcp_auth.origins.parse``), held equal by a test."""
    if not raw.strip():
        return {}
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise OriginTableError(f"MCP_OAUTH_ORIGINS is not JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise OriginTableError("MCP_OAUTH_ORIGINS must be a JSON object: origin -> [hosts]")
    by_host: dict[str, str] = {}
    for origin, hosts in document.items():
        if not isinstance(origin, str) or not ORIGIN_PATTERN.fullmatch(origin):
            raise OriginTableError(
                f"MCP_OAUTH_ORIGINS names {origin!r}, which is not an https origin without a path "
                "(an http origin is allowed on a loopback host only, for tests)"
            )
        if not isinstance(hosts, list) or not hosts or not all(isinstance(h, str) for h in hosts):
            raise OriginTableError(f"MCP_OAUTH_ORIGINS[{origin!r}] must be a list of Host values")
        for host in hosts:
            key = host.strip().lower()
            if not key or key in by_host:
                raise OriginTableError(
                    f"MCP_OAUTH_ORIGINS maps Host {host!r} twice or names an empty Host"
                )
            by_host[key] = origin
    return by_host


def www_authenticate(kind: str, origin: str | None) -> str:
    """The contract's exact ``WWW-Authenticate`` values (``www_authenticate``)."""
    if origin is None:
        return f'Bearer realm="{APP_ID}"'
    prm = origin + PRM_PATH
    if kind == "invalid_token":
        return f'Bearer error="invalid_token", resource_metadata="{prm}", scope="{SCOPE}"'
    return f'Bearer resource_metadata="{prm}", scope="{SCOPE}"'


def protected_resource_metadata(origin: str) -> dict[str, Any]:
    """Contract ``ProtectedResourceMetadata`` for one origin (RFC 9728 §2)."""
    return {
        "resource": origin + "/mcp",
        "authorization_servers": [origin],
        "scopes_supported": [SCOPE],
        "bearer_methods_supported": ["header"],
        "resource_name": "miForge",
    }


def source_of(request: Request) -> str:
    """Display only (the operator's Connected clients page and the legacy counts)."""
    return client_address(request.client.host if request.client else None, request.headers)


@dataclass
class LegacyCounter:
    """Uses of the static token since the last push, per (source, user agent)."""

    pending: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def add(self, source: str, agent: str) -> None:
        at = datetime.now(UTC).isoformat()
        entry = self.pending.setdefault(
            (source, agent),
            {"source_address": source, "user_agent": agent, "count": 0, "first_used_at": at},
        )
        entry["count"] += 1
        entry["last_used_at"] = at

    def take(self) -> list[dict[str, Any]]:
        uses = list(self.pending.values())
        self.pending.clear()
        return uses

    def put_back(self, uses: list[dict[str, Any]]) -> None:
        for use in uses:
            key = (use["source_address"], use["user_agent"])
            if key in self.pending:
                self.pending[key]["count"] += use["count"]
                self.pending[key]["first_used_at"] = use["first_used_at"]
            else:
                self.pending[key] = dict(use)


class BackendAuth:
    """The pod's calls to the backend's ``/internal/mcp-auth`` routes. ``transport`` lets a test
    reach an in-process backend; production uses the network."""

    def __init__(
        self,
        api_url: str,
        identity: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        legacy_window_ends_on: str | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=api_url,
            timeout=httpx.Timeout(10.0, connect=3.0),
            headers={"X-Miforge-Agent": identity},
            transport=transport,
        )
        self.counter = LegacyCounter()
        self.window_ends_on = legacy_window_ends_on or None
        self._lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def introspect(
        self, value: str, resource: str | None, source: str, agent: str
    ) -> dict[str, Any]:
        response = await self._http.post(
            "/internal/mcp-auth/introspect",
            json={
                "token_sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                "resource": resource,
                "source_address": source,
                "user_agent": agent[:500],
            },
        )
        response.raise_for_status()
        answer: dict[str, Any] = response.json()
        return answer

    async def push_legacy(self) -> None:
        """Push the pending legacy uses; on failure keep them for the next push."""
        async with self._lock:
            uses = self.counter.take()
            if not uses:
                return
            try:
                response = await self._http.post(
                    "/internal/mcp-auth/legacy-uses", json={"uses": uses}
                )
                response.raise_for_status()
            except httpx.HTTPError:
                self.counter.put_back(uses)
                logger.warning("legacy-token counts not pushed; kept for the next push")

    async def legacy_health(self, accepted: bool) -> dict[str, Any]:
        await self.push_legacy()
        params: dict[str, Any] = {"accepted": "true" if accepted else "false"}
        if self.window_ends_on:
            params["window_ends_on"] = self.window_ends_on
        response = await self._http.get("/internal/mcp-auth/legacy", params=params)
        response.raise_for_status()
        answer: dict[str, Any] = response.json()
        return answer


class ClientAuthMiddleware(BaseHTTPMiddleware):
    """Every HTTP request but ``/health`` and the metadata needs a live credential: the static
    token during D5's window (counted), a per-client key, or an access token for THIS origin's
    resource (FR-1, FR-12, FR-16, FR-18). It replaces ``BearerAuthMiddleware`` (feature 012)."""

    def __init__(
        self,
        app: Any,
        *,
        legacy_token: str,
        origins: dict[str, str],
        backend: BackendAuth,
    ) -> None:
        super().__init__(app)
        self._legacy = legacy_token
        self._origins = origins
        self._backend = backend

    def _origin(self, request: Request) -> str | None:
        return self._origins.get((request.headers.get("host") or "").strip().lower())

    @staticmethod
    def _refuse(kind: str, origin: str | None) -> Response:
        detail = (
            "Invalid or expired credential" if kind == "invalid_token" else "Credential required"
        )
        return JSONResponse(
            {"detail": detail},
            status_code=401,
            headers={"WWW-Authenticate": www_authenticate(kind, origin)},
        )

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in OPEN_PATHS:
            return await call_next(request)
        origin = self._origin(request)
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            return self._refuse("no_credential", origin)
        provided = header[7:].strip()
        if not provided:
            return self._refuse("no_credential", origin)
        # Bytes, not str: `hmac.compare_digest` raises TypeError on a non-ASCII str (MIS-E2E-117).
        if self._legacy and hmac.compare_digest(
            provided.encode("utf-8"), self._legacy.encode("utf-8")
        ):
            self._backend.counter.add(source_of(request), request.headers.get("user-agent", ""))
            return await call_next(request)
        if not CANDIDATE.fullmatch(provided):
            return self._refuse("invalid_token", origin)
        try:
            answer = await self._backend.introspect(
                provided,
                None if origin is None else origin + "/mcp",
                source_of(request),
                request.headers.get("user-agent", ""),
            )
        except httpx.HTTPError:
            logger.warning("token check unavailable: the backend did not answer")
            return JSONResponse(
                {"unavailable": "backend", "reason": "The credential could not be checked."},
                status_code=503,
                headers={"Retry-After": "5"},
            )
        if answer.get("active") is not True:
            return self._refuse("invalid_token", origin)
        return await call_next(request)
