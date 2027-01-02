"""The re-verdict tools (016 FTASKS 30.8): ``forge_wsp_preview_reverdict``,
``forge_wsp_record_reverdict`` and ``forge_wsp_list_reverdicts``, through the LIVE server
(``build_server``) and the real ``ForgeClient`` over an ``httpx`` mock transport: removing a
registration or changing a call's method, path or body turns these red."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from mcp_server.config import MCPSettings
from mcp_server.context import GATED_TOOLS
from mcp_server.health_gate import HealthGate
from mcp_server.server import build_server
from mcp_server.tools import wsp as wsp_tools

RUN = "wsp_0123456789ab"
TOOLS = {
    "forge_wsp_preview_reverdict": ("read", "GET", f"/api/v1/wsp/runs/{RUN}/reverdict"),
    "forge_wsp_list_reverdicts": ("read", "GET", f"/api/v1/wsp/runs/{RUN}/reverdicts"),
    "forge_wsp_record_reverdict": ("write", "POST", f"/api/v1/wsp/runs/{RUN}/reverdicts"),
}


@pytest.fixture(autouse=True)
def _open_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unavailable(self: Any, *_: str) -> None:
        return None

    monkeypatch.setattr(HealthGate, "unavailable", unavailable)


def _server(answer: Any, status: int = 200) -> tuple[Any, list[httpx.Request]]:
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=answer)

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1",
        transport=httpx.MockTransport(handler),
        headers={"X-Miforge-Agent": client.identity},
    )
    return mcp, seen


def test_each_is_in_the_live_registry_with_its_hint() -> None:
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    for name, (kind, _method, _path) in TOOLS.items():
        tool = tools[name]
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is (kind == "read"), name
        assert tool.input_schema["properties"]["run_id"]["pattern"] == wsp_tools.WSP_RUN_ID_PATTERN
    assert GATED_TOOLS["forge_wsp_record_reverdict"] == "wsp_reverdict"


@pytest.mark.mcp_fake_is_not_a_route_answer(
    reason="a minimal echo: these tests pin the request each tool sends, not the answer"
)
@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_each_sends_exactly_one_documented_request(tool: str) -> None:
    _kind, method, path = TOOLS[tool]
    mcp, seen = _server({"run_id": RUN}, status=201 if method == "POST" else 200)
    asyncio.run(mcp.call_tool(tool, {"run_id": RUN}))
    assert [(r.method, r.url.path, r.url.query) for r in seen] == [(method, path, b"")]
    assert seen[0].content in (b"", b"null")


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_a_run_id_that_is_not_a_wsp_id_is_refused_before_any_request(tool: str) -> None:
    mcp, seen = _server({})
    result = asyncio.run(mcp.call_tool(tool, {"run_id": "../wsp_1"}))
    assert result.is_error and seen == []
    assert json.dumps(seen) == "[]"
