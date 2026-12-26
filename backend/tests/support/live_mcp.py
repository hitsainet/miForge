"""Call one MCP tool through the LIVE registry, with the network replaced by the live app.

``build_server`` (the registry production serves) and the real ``ForgeClient``; only the
client's transport is swapped for an ASGI transport onto the FastAPI app under test, so a tool
call reaches the real route, which reads the real manifests on disk. Every request the tool
makes is recorded as ``"METHOD /path"``, so a test asserts the request path and the call count,
not "it was called" (global review rule: payload and count).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx


def call(app: Any, tool: str, arguments: dict[str, Any]) -> tuple[Any, list[str]]:
    """``(answer, requests)``: the tool's parsed answer and every request it made."""
    from mcp_server.config import MCPSettings
    from mcp_server.health_gate import HealthGate
    from mcp_server.server import build_server

    async def open_gate(self: Any, *_: str) -> None:
        return None

    seen: list[str] = []
    original = HealthGate.unavailable
    HealthGate.unavailable = open_gate  # type: ignore[method-assign]
    try:
        mcp, client = build_server(MCPSettings(auth_token="x" * 32))
        app_transport = httpx.ASGITransport(app=app)

        class Recording(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                seen.append(f"{request.method} {request.url.path}")
                return await app_transport.handle_async_request(request)

        client._http = httpx.AsyncClient(base_url="http://backend/api/v1", transport=Recording())
        result = asyncio.run(mcp.call_tool(tool, arguments))
    finally:
        HealthGate.unavailable = original  # type: ignore[method-assign]
    return json.loads(result.content[0].text), seen


def registered(tool: str) -> bool:
    """Whether ``tool`` is in the live registry ``build_server`` returns."""
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert len(names) >= 80, "the registry is not the production one"
    return tool in names


def call_text(app: Any, tool: str, arguments: dict[str, Any]) -> tuple[str, bool, list[str]]:
    """``(text, is_error, requests)``: as :func:`call`, for an answer that may be a refusal
    (``<code>: <message>`` then ``fix:`` and ``next:``), which is not JSON."""
    from mcp_server.config import MCPSettings
    from mcp_server.health_gate import HealthGate
    from mcp_server.server import build_server

    async def open_gate(self: Any, *_: str) -> None:
        return None

    seen: list[str] = []
    original = HealthGate.unavailable
    HealthGate.unavailable = open_gate  # type: ignore[method-assign]
    try:
        mcp, client = build_server(MCPSettings(auth_token="x" * 32))
        app_transport = httpx.ASGITransport(app=app)

        class Recording(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                seen.append(f"{request.method} {request.url.path}")
                return await app_transport.handle_async_request(request)

        client._http = httpx.AsyncClient(base_url="http://backend/api/v1", transport=Recording())
        try:
            result = asyncio.run(mcp.call_tool(tool, arguments))
        except Exception as exc:  # a tool error raised rather than returned
            return str(exc), True, seen
    finally:
        HealthGate.unavailable = original  # type: ignore[method-assign]
    return (
        result.content[0].text,
        bool(getattr(result, "is_error", getattr(result, "isError", False))),
        seen,
    )
