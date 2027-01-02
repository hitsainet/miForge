"""Every READ route the live app serves reaches BOTH surfaces, or a reasoned row says why not.

2026-12-21 (operator directive after the bundle-import gap: "fix the gap comprehensively"). The
parity guard (``test_ui_mcp_parity.py``) holds every WRITE route to a mounted UI call and a deployed
tool; ``test_mcp_parity.py`` holds every read route to a tool. Nothing held a read route to the
UI, so the audit found 22 reads only MCP reached, and 9 WSP reads only the UI reached (behind
"temporary" rows a year stale). This file closes that:

- the routes are the LIVE app's (``guard.served()``: ``create_app().openapi()``);
- the MCP side is the LIVE registry built with the DEPLOYED categories (``guard.mcp_coverage()``,
  which joins each registered tool to its ledger call; ``test_mcp_parity`` proves the ledger is
  what the tool sends), never a grep of the tool modules;
- the UI side is the generated call index (``frontend/parity/ui-call-index.json``, mounted calls
  only, from ``src/main.tsx``; ``npm run parity:check`` keeps it current in CI).

Each missing side needs a row: ``ROUTE_EXEMPT`` (MCP) or ``UI_READ_EXEMPT`` (UI), each with a
reason. A row for a side that is present is stale and fails too.

Control (recorded in the commit): deleting ``forge_wsp_import_bundle``'s ``@mcp.tool`` and
``forge_wsp_list_bundles``' turns this file red (and ``test_wsp_bundle_import_tool.py``).
"""

from __future__ import annotations

import pytest

from tests.support.mcp_ledger import ROUTE_EXEMPT, UI_READ_EXEMPT
from tests.support.parity import guard

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def sides() -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str]]]:
    reads = {key for key in guard.served() if key[0] == "GET"}
    mcp = set(guard.mcp_coverage())
    ui, unknown = guard.ui_coverage(guard.ui_index())
    assert unknown == []
    return reads, mcp, set(ui)


def test_the_inputs_can_see(sides: tuple[set[tuple[str, str]], ...]) -> None:
    reads, mcp, ui = sides
    # Known-true values first, so an empty input cannot pass vacuously.
    assert ("GET", "/api/v1/wsp/bundles") in reads
    assert ("GET", "/api/v1/wsp/bundles") in mcp and ("GET", "/api/v1/wsp/bundles") in ui
    assert ("POST", "/api/v1/wsp/bundles/import") in mcp
    assert ("POST", "/api/v1/wsp/bundles/import") in ui
    assert len(reads) > 80 and len(mcp & reads) > 75 and len(ui & reads) > 75


def test_every_read_route_has_a_tool_or_a_reason(
    sides: tuple[set[tuple[str, str]], ...],
) -> None:
    reads, mcp, _ = sides
    gaps = sorted(key for key in reads - mcp if key not in ROUTE_EXEMPT)
    assert gaps == [], (
        f"GAP: read routes no deployed MCP tool calls: {gaps}. fix: add a tool (and its "
        "EXPECTED_CALLS row), or a ROUTE_EXEMPT reason if it is genuinely not operator-facing."
    )
    stale = sorted(key for key in ROUTE_EXEMPT if key in mcp)
    assert stale == [], f"ROUTE_EXEMPT rows for routes a tool now calls: {stale}"


def test_every_read_route_has_a_mounted_ui_call_or_a_reason(
    sides: tuple[set[tuple[str, str]], ...],
) -> None:
    reads, _, ui = sides
    gaps = sorted(key for key in reads - ui if key not in UI_READ_EXEMPT)
    assert gaps == [], (
        f"GAP: read routes no mounted UI call reaches: {gaps}. fix: add a mounted caller, then "
        "`npm run parity:index`; or a UI_READ_EXEMPT reason in tests/support/mcp_ledger.py."
    )
    stale = sorted(key for key in UI_READ_EXEMPT if key in ui or key not in reads)
    assert stale == [], f"UI_READ_EXEMPT rows that are stale: {stale}"


def test_every_reason_says_something() -> None:
    short = [k for k, v in {**ROUTE_EXEMPT, **UI_READ_EXEMPT}.items() if len(v.strip()) < 20]
    assert short == []
