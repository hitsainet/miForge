"""miForge never writes lens state (024 FR-024.11; BRD-MIFORGE-JSPACE-001 BR-004; ADR-030).

A lens is checked against weights **by identity** (D9(a), D16): the app holding the lens
compares the identity it recorded with the one served now. miForge's part is to serve
identities. It never clears, resets or marks a lens fresh, in miWorkbench or miServer, through
any surface:

1. **clients/**: every sibling call is in the declared inventory
   (``tests/support/sibling_calls.DECLARED``), checked in both directions, and no call targets a
   lens path except a declared lens *read*;
2. **the live route table** (``mounted_api_routes(create_app())``): a route whose path names a
   lens answers ``GET`` only;
3. **the live MCP registry** (``build_server``): a tool whose name names a lens is read-only.

Controls (024 build record): M13 plants a ``client.post`` to a miWorkbench lens path in
``clients/miworkbench.py``; M13b plants a ``POST`` lens route; M13c drops a declared call.
"""

from __future__ import annotations

import asyncio
import re

from tests.support import sibling_calls

#: A path or tool name that names lens state: J-Lens, a lens, a weights identity, a watchlist.
LENS = re.compile(r"j-?lens|(^|[/_-])lens([/_-]|$)|weights[-_]identity|watchlist", re.I)
READS = {"GET", "HEAD"}


class TestTheClientInventory:
    def test_every_sibling_call_is_declared_and_every_declared_call_exists(self) -> None:
        found = {site.key: site for site in sibling_calls.sites()}
        undeclared = sorted(set(found) - set(sibling_calls.DECLARED))
        gone = sorted(set(sibling_calls.DECLARED) - set(found))
        assert not undeclared, (
            f"clients/ makes sibling calls nobody declared: "
            f"{[(k, found[k].line) for k in undeclared]}. Declare each in "
            f"tests/support/sibling_calls.DECLARED with why it changes no lens or weights state."
        )
        assert not gone, (
            f"declared sibling calls the walk no longer finds: {gone}. A changed layout or "
            f"receiver hides calls from this guard: fix the walk or the declaration."
        )

    def test_every_module_that_imports_httpx_yields_a_call_site(self) -> None:
        with_sites = {site.module for site in sibling_calls.sites()}
        importing = set(sibling_calls.http_modules())
        assert importing, "the walk found no module importing httpx under clients/"
        assert importing - with_sites == set(sibling_calls.TYPE_ONLY), (
            "a module imports httpx but the walk sees no call in it: the walk is blind to its "
            "receiver, or the module belongs in TYPE_ONLY with a reason"
        )


class TestNoLensWrite:
    def test_no_client_call_targets_a_lens_path_except_a_declared_read(self) -> None:
        for site in sibling_calls.sites():
            if LENS.search(site.path):
                assert site.key in sibling_calls.LENS_READS, (
                    f"clients/{site.module}.py:{site.line} {site.method} {site.path} targets "
                    f"lens state: miForge serves identities and never writes a lens (FR-024.11)"
                )
        for module, method, path in sibling_calls.LENS_READS:
            assert method in READS, f"{module} {method} {path}: a lens call must be a read"

    def test_no_write_anywhere_in_the_source_targets_a_lens_path(self) -> None:
        """Not only ``clients/``: a lens write from ``services/``, a task or a tool is the same
        breach (024 review, G1: one planted in ``services/approval_gates.py`` passed every guard).
        miForge's own lens routes are reads (the route-table test below), so no write path of
        miForge's own names a lens either."""
        writes = sibling_calls.write_calls()
        assert len(writes) > 100, "the walk is not reading backend/src"
        hits = [site for site in writes if LENS.search(site.path)]
        assert not hits, (
            f"write calls naming lens state: {[(s.module, s.line, s.method, s.path) for s in hits]}"
            ": miForge serves identities and never writes a lens (FR-024.11)"
        )

    def test_no_route_writes_lens_state(self) -> None:
        from api.app import create_app
        from api.route_table import mounted_api_routes

        routes = mounted_api_routes(create_app())
        assert len(routes) > 100, "the route table is not the production one"
        for route in routes:
            if LENS.search(route.path):
                assert set(route.methods or ()) <= READS, (
                    f"{sorted(route.methods or ())} {route.path} names lens state and writes: "
                    f"miForge never clears or marks a lens (FR-024.11)"
                )

    def test_no_tool_writes_lens_state(self) -> None:
        from mcp_server.config import MCPSettings
        from mcp_server.server import build_server

        mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
        tools = asyncio.run(mcp.list_tools())
        assert len(tools) >= 80, "the registry is not the production one"
        # Not vacuous (024-2 review of 024-1: the check below read ``readOnlyHint``, an attribute
        # ToolAnnotations does not have, and passed only because no tool name matched).
        assert "forge_jlens_impact" in {t.name for t in tools if LENS.search(t.name)}
        for tool in tools:
            if LENS.search(tool.name):
                assert (
                    tool.annotations is not None and tool.annotations.read_only_hint is True
                ), f"{tool.name} names lens state and is not read-only (FR-024.11)"
