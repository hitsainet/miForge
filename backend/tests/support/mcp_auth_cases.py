"""The conformance harness for the suite contract's cases (feature 023; BRD-SUITE-MCPAUTH-001
BR-14): every case of the vendored cases file, run against miForge's real routes and stores.

**What is real.** The backend app (``create_app``, the world's migrated database), the MCP pod's
app (``build_server`` + ``build_http_app``, its middleware asking the backend over an in-process
transport instead of the network), the approval queue and its decision routes, the Connected
clients routes, and the pruning entry point. **What the harness controls:** the clock
(``approval_service.now`` and ``mcp_auth.service.now``, the contract's ``clock_advance``), the
transports, and the origin table.

Each step kind maps onto the routes as the cases file's ``step_kinds`` says. Nothing here decides
what the contract means: placeholders, expectations and macros are read from the vendored file.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit

import httpx
import jsonschema
import sqlalchemy as sa

REPO = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPO / "docs" / "schemas" / "mistudio-mcp-client-approval-v1.json"
CASES_PATH = REPO / "docs" / "schemas" / "mistudio-mcp-client-approval-cases-v1.json"

APP = "miforge"
ORIGIN = "https://mcp-forge.test"
OTHER_ORIGIN = "https://mcp-forge-public.test"
UNMAPPED_ORIGIN = "https://k8s-miforge.test"
ORIGINS = {ORIGIN: ["mcp-forge.test"], OTHER_ORIGIN: ["mcp-forge-public.test"]}
LEGACY_TOKEN = "legacy-" + "l" * 40
USER_AGENT = "conformance-browser/1"
AGENT_IDENTITY = "agent:conformance"
PROTOCOL = "2025-06-18"


def contract() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    return document


def cases_document() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    return document


class Clock:
    """The app's clock for a case (contract ``clock_advance``)."""

    def __init__(self) -> None:
        self.at = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.at

    def advance(self, seconds: int) -> None:
        self.at += timedelta(seconds=seconds)


@dataclass
class Harness:
    """One case's state: the two apps, the clock, the placeholders, the captured log."""

    backend: Any
    pod: Any
    engine: Any
    clock: Clock
    session_factory: Any
    log_records: list[logging.LogRecord]
    values: dict[str, Any] = field(default_factory=dict)
    trace: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ placeholders

    def const(self, path: str) -> Any:
        node: Any = contract()["constants"]
        for part in path.split("."):
            node = node[part]
        return node

    def resolve(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: self.resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.resolve(v) for v in value]
        if not isinstance(value, str):
            return value
        if value.startswith("$const:"):
            expression = value[len("$const:") :]
            if "+" in expression:
                path, extra = expression.split("+", 1)
                return int(self.const(path)) + int(extra)
            return self.const(expression)
        text = value
        while "{random43}" in text:
            text = text.replace("{random43}", secrets.token_urlsafe(32), 1)

        def sub(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in self.values:
                raise KeyError(f"placeholder {{{name}}} is not set")
            return str(self.values[name])

        text = re.sub(r"\{([a-z_0-9]+)\}", sub, text)
        arithmetic = re.fullmatch(r"(-?\d+)\+(\d+)", text)
        if arithmetic and value != text:
            return int(arithmetic.group(1)) + int(arithmetic.group(2))
        return text

    # ------------------------------------------------------------------ HTTP

    def _client(self, served_by: str, origin: str) -> httpx.AsyncClient:
        app = self.pod if served_by == "mcp pod" else self.backend
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=origin, follow_redirects=False
        )

    async def request(
        self, served_by: str, origin: str, method: str, path: str, **kwargs: Any
    ) -> httpx.Response:
        headers = {"User-Agent": USER_AGENT, **(kwargs.pop("headers", None) or {})}
        async with self._client(served_by, origin) as http:
            return await http.request(method, path, headers=headers, **kwargs)

    async def operator(self, method: str, path: str, agent: bool = False, **kw: Any) -> Any:
        headers = {"X-Miforge-Agent": AGENT_IDENTITY} if agent else {}
        return await self.request("backend", ORIGIN, method, path, headers=headers, **kw)

    # ------------------------------------------------------------------ stores

    def count(self, table: str, where: str = "") -> int:
        with self.engine.connect() as conn:
            return int(conn.execute(sa.text(f"SELECT COUNT(*) FROM {table} {where}")).scalar_one())

    def connection_approvals(self) -> int:
        return self.count("mf_approvals", "WHERE action = 'mcp_client_connect'")


def validate(definition: str, value: Any) -> None:
    document = contract()
    schema = {"$defs": document["$defs"], "$ref": f"#/$defs/{definition}"}
    jsonschema.Draft202012Validator(schema).validate(value)


def dotted(value: Any, path: str) -> Any:
    node = value
    for part in path.split("."):
        node = node[part]
    return node


def www_authenticate(key: str, origin: str) -> str:
    template: str = contract()["www_authenticate"][key]
    prm = origin + contract()["constants"]["paths"]["protected_resource_metadata"]
    return template.replace("{prm_url}", prm).replace("{app_id}", APP)


def encodings(value: str) -> set[str]:
    """The value and every form a leak could take (memory leak-tests-must-look-for-the-encoded-
    form): base64, base64url (padded and not), percent-encoded."""
    raw = value.encode("utf-8")
    forms = {
        value,
        base64.b64encode(raw).decode(),
        base64.urlsafe_b64encode(raw).decode(),
        base64.urlsafe_b64encode(raw).decode().rstrip("="),
        quote(value, safe=""),
    }
    return {f for f in forms if len(f) >= 8}


def redirect_parts(location: str) -> tuple[str, dict[str, str]]:
    parts = urlsplit(location)
    base = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    query = {k: v[0] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
    return base, query


def without_query(uri: str) -> str:
    parts = urlsplit(uri)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
