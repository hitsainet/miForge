"""Feature 034 (FR-034.33; FTASKS 3.6): a nonlinear repair never arms, attaches or loads anything in
miServer. miForge's only sibling calls to miServer are reads (every ``miserver`` row of the live
inventory ``tests/support/sibling_calls.DECLARED`` is a ``GET``, and that inventory is held to the
calls ``clients/`` really makes by ``test_never_clears.py``), and no tool in the live MCP registry
(``build_server``) names an arm.

Control M20 (a declared ``POST`` miServer row planted in ``DECLARED``) turns the first test red.
"""

from __future__ import annotations

import asyncio

from tests.support import sibling_calls


def test_every_declared_miserver_call_is_a_get() -> None:
    rows = [key for key in sibling_calls.DECLARED if key[0] == "miserver"]
    assert rows, "the inventory declares no miServer call: the guard reads nothing"
    writes = [key for key in rows if key[1] != "GET"]
    assert not writes, f"miForge declares miServer calls that are not reads: {writes}"
    # And the walk finds no miServer call outside the inventory (the live sites, not the table).
    found = [site for site in sibling_calls.sites() if site.module == "miserver"]
    assert found and all(site.method == "GET" for site in found), [
        (s.method, s.path, s.line) for s in found
    ]


def test_no_live_tool_name_contains_arm() -> None:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    names = [t.name for t in asyncio.run(mcp.list_tools())]
    assert len(names) >= 80, "the registry is not the production one"
    assert any(n.startswith("forge_wsp_") for n in names)
    assert not [n for n in names if "arm" in n.lower()]
