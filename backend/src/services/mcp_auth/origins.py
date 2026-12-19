"""The OAuth origin table (suite contract ``mistudio.mcp-client-approval/v1``, ``origins``).

Each app is configured with its external https MCP origins (scheme and host, no path), each with
the ``Host`` header values that reach the app for it. The issuer, the resource, the protected
resource metadata URL and every endpoint URL are derived from the origin a request arrived on;
**nothing is derived from ``X-Forwarded-*``** (P0 §4). A ``Host`` the table does not map is not an
OAuth origin.

The MCP pod reads the same variable and carries its own copy of this parser
(``mcp_server/oauth.py``: the pod does not import the backend); ``tests/unit/mcp/
test_oauth_origins.py`` holds the two to the same answers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

#: ``Origin`` in the contract: https on any host, or http on a loopback host (tests only).
ORIGIN_PATTERN = re.compile(
    r"^(https://[a-z0-9.-]+(:[0-9]{1,5})?|http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]{1,5})?)$"
)
MCP_PATH = "/mcp"


class OriginTableError(ValueError):
    """The configured table is not usable; the app refuses to start (contract ``origins``)."""


@dataclass(frozen=True)
class OriginTable:
    """``Host`` (lower case) -> origin."""

    by_host: dict[str, str]

    def origin_for(self, host: str | None) -> str | None:
        """The OAuth origin a request with this ``Host`` belongs to, or ``None``."""
        if not host:
            return None
        return self.by_host.get(host.strip().lower())

    @property
    def origins(self) -> frozenset[str]:
        return frozenset(self.by_host.values())


def parse(raw: str) -> OriginTable:
    """Parse ``{"https://origin": ["host", ...], ...}``; refuse anything else by name."""
    if not raw.strip():
        return OriginTable({})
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
    return OriginTable(by_host)


def resource_of(origin: str) -> str:
    """The origin's MCP resource (contract ``origins.resource``)."""
    return origin + MCP_PATH


def _normalised(value: str) -> str:
    text = value.strip()
    if text.endswith("/"):
        text = text[:-1]
    match = re.match(r"^([A-Za-z][A-Za-z0-9+.-]*://)([^/]*)(.*)$", text)
    if match is None:
        return text
    return match.group(1).lower() + match.group(2).lower() + match.group(3)


def resource_matches(origin: str, presented: str) -> bool:
    """Contract ``origins.resource_parameter``: ``{origin}/mcp`` or ``{origin}`` alone, scheme and
    host lower-cased, one trailing slash ignored."""
    return _normalised(presented) in {origin, resource_of(origin)}
