"""FR-016.65 (WR-66, D34; 016 FTASKS 32.2): WSP repairs; it does not acquire.

The live MCP registry's ``forge_wsp_get_run`` publishes the verdict's ``acquisition`` label in its
output schema and states the boundary sentence; ``forge_howto("wsp")`` states it; and the run page
(``frontend/src/components/panels/wsp/acquisition.ts``) states it in the same words.

Controls: drop the label from the MCP read (the output-schema case goes red); label ``create`` runs
(``tests/unit/wsp/test_objective_scope.py``'s acquisition case goes red).
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from mcp_server.config import MCPSettings
from mcp_server.server import build_server
from mcp_server.tools.core import ACQUISITION_BOUNDARY
from tests.support.mcp_harness import build_harness, call_tool

ROOT = Path(__file__).resolve().parents[4]
FRONTEND = ROOT / "frontend" / "src" / "components" / "panels" / "wsp" / "acquisition.ts"


def _live_tools() -> dict[str, Any]:
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    return {t.name: t for t in asyncio.run(mcp.list_tools())}


def test_the_live_run_read_publishes_the_acquisition_label() -> None:
    tool = _live_tools()["forge_wsp_get_run"]
    schema = tool.output_schema
    text = json.dumps(schema)
    # The run document is embedded under $defs; its verdict declares acquisition (const true) and
    # out_of_scope_moves, and its frozen request objective and scope.
    verdict = schema["$defs"]["miforge-wsp-run-v1.Verdict"]["properties"]
    assert verdict["acquisition"] == {"const": True, "type": "boolean"}
    assert "out_of_scope_moves" in verdict
    request = schema["$defs"]["miforge-wsp-run-v1.FrozenRequest"]["properties"]
    assert {"objective", "scope"} <= set(request)
    assert "acquisition" in text
    assert ACQUISITION_BOUNDARY in (tool.description or "")


def test_the_howto_states_the_boundary_sentence() -> None:
    mcp, _ = build_harness()
    answer = call_tool(mcp, "forge_howto", {"topic": "wsp"}, check=False)
    assert ACQUISITION_BOUNDARY in json.dumps(answer)


def test_the_run_page_states_the_same_words() -> None:
    source = FRONTEND.read_text(encoding="utf-8")
    match = re.search(r"ACQUISITION_BOUNDARY =\s*((?:'[^']*'\s*\+?\s*)+);", source)
    assert match is not None, "acquisition.ts no longer declares ACQUISITION_BOUNDARY"
    words = "".join(re.findall(r"'([^']*)'", match.group(1)))
    assert words == ACQUISITION_BOUNDARY
