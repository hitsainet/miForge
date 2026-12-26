"""The agent recipe "Before you report a lens result after a miForge change" names only live tools
(024 FR-024.18; task 8.7).

The recipe is in ``manual/docs/integrations/mcp-server.md`` (miWorkbench places its own copy in the
Agent Operator Guide, JSPACE-002 BR-130, and checks the ``miserver_*`` names there). Every
``forge_*`` name in miForge's copy must be in the registry ``build_server`` returns, so the recipe
cannot send an agent to a tool that does not exist.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAGE = REPO / "manual" / "docs" / "integrations" / "mcp-server.md"
HEADING = "## Before you report a lens result after a miForge change"


def _recipe() -> str:
    text = PAGE.read_text(encoding="utf-8")
    assert text.count(HEADING) == 1, f"{PAGE.name} has no recipe heading {HEADING!r}"
    section = text.split(HEADING, 1)[1]
    return section.split("\n## ", 1)[0]


def test_every_forge_tool_the_recipe_names_is_live() -> None:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    named = set(re.findall(r"\bforge_[a-z_]+\b", _recipe()))
    # The recipe's own steps: the lineage, the identity reads and the impact read.
    assert {
        "forge_get_checkpoint_lineage",
        "forge_get_checkpoint",
        "forge_jlens_impact",
    } <= named
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    live = {t.name for t in asyncio.run(mcp.list_tools())}
    assert len(live) >= 80, "the registry is not the production one"
    assert named <= live, f"the recipe names tools the live registry does not hold: {named - live}"


REPAIR = "## Repair a stale lens layer with WSP"


def test_every_forge_tool_the_repair_recipe_names_is_live() -> None:
    """Feature 025 (FTASKS 5.5): the repair recipe, the same way."""
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    text = PAGE.read_text(encoding="utf-8")
    assert text.count(REPAIR) == 1, f"{PAGE.name} has no recipe heading {REPAIR!r}"
    section = text.split(REPAIR, 1)[1].split("\n## ", 1)[0]
    named = set(re.findall(r"\bforge_[a-z_]+\b", section))
    assert {
        "forge_list_providers",
        "forge_wsp_inspect_weights",
        "forge_wsp_validate_run",
        "forge_wsp_start_run",
        "forge_wsp_get_run",
    } <= named
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    live = {t.name for t in asyncio.run(mcp.list_tools())}
    assert len(live) >= 80, "the registry is not the production one"
    assert named <= live, f"the recipe names tools the live registry does not hold: {named - live}"
