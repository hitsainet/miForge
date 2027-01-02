"""Feature 034 (FTASKS 5.4): the manual's MLP sections name only live tools.

``manual/docs/guides/runs.md`` "Repair an MLP probe" and the ``wsp_mlp_enabled`` row of
``manual/docs/operators/settings.md``: every ``forge_*`` name in them must be in the registry
``build_server`` returns, so the manual cannot send an operator or agent to a tool that does not
exist. The sections themselves must exist (a removed section is red, not vacuously green).
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "manual" / "docs" / "guides" / "runs.md"
SETTINGS = REPO / "manual" / "docs" / "operators" / "settings.md"
HEADING = "### Repair an MLP probe"
SETTING_TEXT = (
    "WSP MLP probe repair.** Off until a live repair has passed. Turning it off refuses new "
    "bundles and new runs; runs already started keep going."
)


def _runs_section() -> str:
    text = RUNS.read_text(encoding="utf-8")
    assert text.count(HEADING) == 1, f"{RUNS.name} has no heading {HEADING!r}"
    return re.split(r"\n#{2,3} ", text.split(HEADING, 1)[1], maxsplit=1)[0]


def _setting_row() -> str:
    rows = [
        line
        for line in SETTINGS.read_text(encoding="utf-8").splitlines()
        if line.startswith("| `wsp_mlp_enabled` |")
    ]
    assert len(rows) == 1, f"{SETTINGS.name} has no single wsp_mlp_enabled row"
    return rows[0]


def _live() -> set[str]:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    live = {t.name for t in asyncio.run(mcp.list_tools())}
    assert len(live) >= 80, "the registry is not the production one"
    return live


def test_the_mlp_sections_say_what_they_must() -> None:
    section = _runs_section()
    for word in ("mlp_refit", "unit_table", "unit_top_rows", "dead_units", "wsp_mlp_enabled"):
        assert word in section, word
    row = _setting_row()
    assert "| `false` |" in row and SETTING_TEXT in row


def test_every_forge_tool_the_mlp_sections_name_is_live() -> None:
    named = set(re.findall(r"\bforge_[a-z_]+\b", _runs_section() + _setting_row()))
    assert {
        "forge_wsp_import_bundle",
        "forge_wsp_validate_run",
        "forge_wsp_start_run",
        "forge_wsp_get_run",
    } <= named
    live = _live()
    assert named <= live, f"the MLP sections name tools the live registry lacks: {named - live}"
