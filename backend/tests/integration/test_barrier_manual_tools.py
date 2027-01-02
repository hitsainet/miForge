"""Feature 034-B (FTASKS 15.4): the manual's barrier sections say what they must and name only
live tools.

``manual/docs/guides/runs.md`` "Repair a barrier probe" and the ``wsp_barrier_enabled`` row of
``manual/docs/operators/settings.md``: every ``forge_*`` name in them must be in the registry
``build_server`` returns, so the manual cannot send an operator or agent to a tool that does not
exist; every refusal code the section names must be one the API maps to a status, so it cannot
teach a code nothing raises under that name. The sections themselves must exist (a removed
section is red, not vacuously green).
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "manual" / "docs" / "guides" / "runs.md"
SETTINGS = REPO / "manual" / "docs" / "operators" / "settings.md"
HEADING = "### Repair a barrier probe"
SETTING_TEXT = (
    "WSP barrier probe repair.** Off until a live barrier repair has passed. Turning it off "
    "refuses new bundles, new runs and new re-scores; runs and re-scores already started keep "
    "going."
)
TAKES_EFFECT_NOW = "| Takes effect now |"


def _runs_section() -> str:
    text = RUNS.read_text(encoding="utf-8")
    assert text.count(HEADING) == 1, f"{RUNS.name} has no heading {HEADING!r}"
    return re.split(r"\n#{2,3} ", text.split(HEADING, 1)[1], maxsplit=1)[0]


def _settings_row(prefix: str) -> str:
    rows = [
        line
        for line in SETTINGS.read_text(encoding="utf-8").splitlines()
        if line.startswith(prefix)
    ]
    assert len(rows) == 1, f"{SETTINGS.name} has no single row starting {prefix!r}"
    return rows[0]


def _names(text: str) -> set[str]:
    """Every backticked lower-case identifier, whole (never a substring of a longer name)."""
    return set(re.findall(r"`([a-z][a-z0-9_]*)`", text))


def _live() -> set[str]:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    live = {t.name for t in asyncio.run(mcp.list_tools())}
    assert len(live) >= 80, "the registry is not the production one"
    return live


def test_the_barrier_sections_say_what_they_must() -> None:
    section = _runs_section()
    named = _names(section)
    for word in (
        "wsp_barrier_enabled",
        "barrier_objective",
        "fewer_false_fires",
        "more_coverage",
        "wsp_barrier_objective_required",
        "wsp_operation_not_supported_for_kind",
        "wsp_barrier_coverage_set_missing",
        "wsp_barrier_disabled",
        "wsp_barrier_external_refused",
        "barrier_rates",
        "margin_quantiles",
        "barrier_cover",
        "floor_failed",
        "regressed",
    ):
        assert word in named, word
    # The four things the section exists to explain, in plain words.
    for phrase in (
        "**The structural bar.**",
        "**The floor.**",
        "**Why a barrier cannot be created from zero.**",
        "**Why WSP never arms a barrier.**",
        "never offset a loss",
    ):
        assert phrase in section, phrase
    row = _settings_row("| `wsp_barrier_enabled` |")
    assert "| `false` |" in row and SETTING_TEXT in row
    assert "`wsp_barrier_enabled`" in _settings_row(TAKES_EFFECT_NOW)


def test_every_refusal_code_the_barrier_section_names_is_mapped() -> None:
    from api.app import REFUSAL_STATUS

    codes = {
        n for n in _names(_runs_section()) if n.startswith("wsp_") and n != "wsp_barrier_enabled"
    }
    assert "wsp_barrier_objective_required" in codes
    unmapped = codes - set(REFUSAL_STATUS)
    assert not unmapped, f"the barrier section names codes the API does not map: {unmapped}"


def test_every_forge_tool_the_barrier_sections_name_is_live() -> None:
    named = set(
        re.findall(
            r"\bforge_[a-z_]+\b", _runs_section() + _settings_row("| `wsp_barrier_enabled` |")
        )
    )
    assert {
        "forge_wsp_import_bundle",
        "forge_wsp_validate_run",
        "forge_wsp_start_run",
        "forge_wsp_get_run",
        "forge_wsp_get_candidate_verdict",
    } <= named
    live = _live()
    assert named <= live, f"the barrier sections name tools the live registry lacks: {named - live}"
