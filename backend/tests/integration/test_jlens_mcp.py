"""The ``jlens`` guidance names every tool feature 024 touches, through the live server
(024 FR-024.16; FTDD §10).

``forge_howto(topic="jlens")`` is called through the registry ``build_server`` returns, and every
tool the text names must be in that same registry, so the guidance cannot point an agent at a
tool that does not exist. ``forge_jlens_impact`` (024-2, FR-024.9) is called through the same
registry: its request path, one call, and the answer the route gave.

Controls (024 build record): M12 ``jlens`` removed from the topic ``Literal``; M11
``forge_jlens_impact`` unregistered.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from mcp_server.config import MCPSettings
from mcp_server.server import build_server

#: The tools 024 touches: the four identity reads, the two trees (FR-024.3, .6), the impact read.
TOOLS = (
    "forge_get_checkpoint",
    "forge_get_adapter",
    "forge_list_merges",
    "forge_get_run",
    "forge_get_checkpoint_lineage",
    "forge_get_tree",
    "forge_jlens_impact",
)


def _server() -> Any:
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    return mcp


def test_howto_names_every_tool() -> None:
    import json

    mcp = _server()
    result = asyncio.run(mcp.call_tool("forge_howto", {"topic": "jlens"}))
    answer = json.loads(result.content[0].text)
    assert answer["topic"] == "jlens"
    missing = [tool for tool in TOOLS if tool not in answer["text"]]
    assert not missing, f"the jlens topic does not name {missing}"
    live = {t.name for t in asyncio.run(mcp.list_tools())}
    assert (
        set(TOOLS) <= live
    ), f"the topic names tools not in the live registry: {set(TOOLS) - live}"


def test_howto_says_what_miforge_never_does() -> None:
    import json

    result = asyncio.run(_server().call_tool("forge_howto", {"topic": "jlens"}))
    text = json.loads(result.content[0].text)["text"]
    assert "never clears" in text and "no announcement" in text
    assert "not checked" in text and "neither is a pass" in text


def test_jlens_impact_tool_in_the_live_registry_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool through ``build_server``'s registry onto the live app and a scripted miServer:
    one request to ``/api/v1/jlens/impact``, one GET to miServer, the route's answer unchanged
    (M11: the tool unregistered, red)."""
    from api.app import create_app
    from core.config import reset_settings
    from tests.support import live_mcp
    from tests.support.fake_miserver_jlens import install

    fake = install(monkeypatch)
    try:
        answer, seen = live_mcp.call(create_app(), "forge_jlens_impact", {})
    finally:
        monkeypatch.delenv("MISERVER_BASE_URL")
        reset_settings()
    assert seen == ["GET /api/v1/jlens/impact"]
    assert fake.paths() == [("GET", "/api/jlens/status")]
    assert answer["state"] == "known"
    assert [w["id"] for w in answer["watchlists"]] == ["wl-1", "wl-2"]
