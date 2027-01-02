"""``forge_wsp_import_bundle`` (2026-12-21): the bundle import reached only REST, so 025 8.2 could
not import its bundle from the UI or MCP.

- it is in the LIVE registry (``build_server``), in the ``wsp`` category, a write, not destructive,
  typed, and declares only ``bundle_id`` and ``bundle_sha256`` (no owner, no URL);
- it sends exactly one ``POST /api/v1/wsp/bundles/import`` with ``{owner: miworkbench,
  bundle_id}`` and the digest only when given, and answers what the route answered; a malformed
  id or digest sends nothing. The route's by-id half is in
  ``tests/integration/wsp/test_bundle_import.py``.

Control (recorded in the commit): removing its ``@mcp.tool`` in ``tools/wsp.py`` turns this file
red.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from mcp_server.config import MCPSettings
from mcp_server.health_gate import HealthGate
from mcp_server.server import OUTPUT_SCHEMAS_PATH, build_server

TOOL = "forge_wsp_import_bundle"
SHA = "b" * 64
ROW = {  # the route's answer: ``wsp_bundles.document(row)`` plus ``queued``
    "bundle_sha256": SHA,
    "owner": "miworkbench",
    "bundle_id": "wsb_abc123",
    "bundle_kind": "linear_probe",
    "artifact_kind": "probe",
    "artifact_id": "",
    "model": "",
    "layer": 0,
    "sensitivity": "unknown",
    "bytes": 0,
    "import_status": "importing",
    "import_failure": None,
    "parity_device": None,
    "received_at": "2026-12-21T12:00:00+00:00",
    "received_by": "operator",
    "queued": True,
}


@pytest.fixture(autouse=True)
def _open_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unavailable(self: Any, *_: str) -> None:
        return None

    monkeypatch.setattr(HealthGate, "unavailable", unavailable)


def test_it_is_registered_as_a_wsp_write_and_typed() -> None:
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    tool = {t.name: t for t in asyncio.run(mcp.list_tools())}[TOOL]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert set(tool.input_schema["properties"]) == {"bundle_id", "bundle_sha256"}
    assert tool.input_schema["required"] == ["bundle_id"]
    typed = json.loads(OUTPUT_SCHEMAS_PATH.read_text(encoding="utf-8"))["typed"]
    assert tool.output_schema == typed[TOOL]
    off, _ = build_server(MCPSettings(auth_token="x" * 32, tool_categories="core"))
    assert TOOL not in {t.name for t in asyncio.run(off.list_tools())}


@pytest.mark.parametrize(
    ("arguments", "body"),
    [
        ({"bundle_id": "wsb_abc123"}, {"owner": "miworkbench", "bundle_id": "wsb_abc123"}),
        (
            {"bundle_id": "wsb_abc123", "bundle_sha256": SHA},
            {"owner": "miworkbench", "bundle_id": "wsb_abc123", "bundle_sha256": SHA},
        ),
    ],
)
def test_it_posts_the_import_once_with_exactly_this_body(
    arguments: dict[str, Any], body: dict[str, Any]
) -> None:
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202, json=ROW)

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1",
        transport=httpx.MockTransport(handler),
        headers={"X-Miforge-Agent": client.identity},
    )
    result = asyncio.run(mcp.call_tool(TOOL, arguments))
    assert [(r.method, r.url.path, r.url.query) for r in seen] == [
        ("POST", "/api/v1/wsp/bundles/import", b"")
    ]
    assert json.loads(seen[0].content) == body
    assert result.structured_content == ROW


def test_a_malformed_id_or_digest_sends_nothing() -> None:
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202, json={})

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1", transport=httpx.MockTransport(handler)
    )
    for bad in ({"bundle_id": "nope"}, {"bundle_id": "wsb_abc123", "bundle_sha256": "XY"}):
        result = asyncio.run(mcp.call_tool(TOOL, bad))
        assert getattr(result, "is_error", False) is True
    assert seen == []
