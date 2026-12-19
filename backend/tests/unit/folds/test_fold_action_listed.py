"""026 FTASKS 1.4: ``forge_list_approval_actions`` lists ``intervention_fold`` through the LIVE
registry - the MCP server production serves (``build_server``) calling the real app
(``create_app``) over an ASGI transport, so removing the action from ``APPROVAL_ACTIONS``, the
tool's registration or the route's mount turns this red."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from api.app import create_app
from mcp_server.config import MCPSettings
from mcp_server.health_gate import HealthGate
from mcp_server.server import build_server


@pytest.fixture(autouse=True)
def _open_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unavailable(self: Any, *_: str) -> None:
        return None

    monkeypatch.setattr(HealthGate, "unavailable", unavailable)


def test_the_live_tool_lists_intervention_fold_from_the_live_route() -> None:
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    seen: list[httpx.Request] = []
    app_transport = httpx.ASGITransport(app=create_app())

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return await app_transport.handle_async_request(request)

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1",
        transport=httpx.MockTransport(handler),
        headers={"X-Miforge-Agent": client.identity},
    )
    result = asyncio.run(mcp.call_tool("forge_list_approval_actions", {}))
    body = json.loads(result.content[0].text)
    assert [(r.method, r.url.path) for r in seen] == [("GET", "/api/v1/approvals/actions")]
    assert "intervention_fold" in body["actions"]
    assert "J-Lens" in body["actions"]["intervention_fold"]
    assert body["count"] == len(body["actions"])
