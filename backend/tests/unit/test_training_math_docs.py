"""The training-math documents stay complete and current (ENH-018 028, FTASKS 13.5).

The manual page ``reference/training-math.md`` must hold every topic the math corrections
changed, list every threshold the LIVE register holds with its value, be in the sidebar (an
unlisted page is unreachable from the manual's navigation), and link the release note. The MCP
how-to must serve a ``training`` topic through the live server's schema.
Control: delete a topic's section (or a register row) and this file goes red.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from core.thresholds import REGISTER
from mcp_server.config import MCPSettings
from mcp_server.server import build_server
from mcp_server.tools.core import HOWTO

REPO_ROOT = Path(__file__).resolve().parents[3]
PAGE = REPO_ROOT / "manual" / "docs" / "reference" / "training-math.md"
SIDEBAR = REPO_ROOT / "manual" / "sidebars.ts"

#: Each topic of FR-028.33 / FTASKS 13.1 and a phrase its section must carry.
TOPICS = {
    "## Preference pairs (DPO)": "dpo_beta_absent",
    "## Supervised examples and assistant-only labels": "template_not_prefix_stable",
    "## Reward runs (GRPO)": "k3 = exp(ρ) - ρ - 1",  # noqa: RUF001
    "## Optimizer, master weights and warmup": "lr / W",
    "## Loss plateau": "1.645",
    "## Retention floor": "upper_below_floor",
    "## Records": "lora_B",
    "## Thresholds": "forge_list_thresholds",
}


def _page() -> str:
    return PAGE.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    nxt = text.find("\n## ", start + len(heading))
    return text[start : nxt if nxt != -1 else len(text)]


@pytest.mark.parametrize("heading,phrase", sorted(TOPICS.items()))
def test_each_topic_has_its_section(heading: str, phrase: str) -> None:
    text = _page()
    assert heading in text, f"the manual lost its topic {heading!r}"
    assert phrase in _section(text, heading), (heading, phrase)


def _fmt(value: object) -> str:
    if value is None:
        return "none"
    if isinstance(value, float) and (abs(value) < 1e-3 or abs(value) >= 1e4):
        return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def test_every_live_threshold_is_listed_with_its_value() -> None:
    rows = {
        m.group(1): m.group(2).strip()
        for m in re.finditer(r"^\| `([a-z0-9_]+)` \| ([^|]+)\|", _page(), re.MULTILINE)
    }
    assert len(REGISTER) >= 20, "the register read nothing"
    missing = [t.name for t in REGISTER if t.name not in rows]
    assert not missing, f"thresholds missing from the manual: {missing}"
    wrong = [
        (t.name, rows[t.name], t.value)
        for t in REGISTER
        if not rows[t.name].startswith(_fmt(t.value))
    ]
    assert not wrong, f"manual values differ from the register: {wrong}"
    stale = sorted(set(rows) - {t.name for t in REGISTER})
    assert not stale, f"the manual lists thresholds the register does not hold: {stale}"


def test_the_page_is_in_the_sidebar_and_links_the_release_note() -> None:
    assert "'reference/training-math'" in SIDEBAR.read_text(encoding="utf-8")
    assert "runs.md#math-corrections-of-december-2026-release-note" in _page()


def test_the_live_howto_serves_the_training_topic() -> None:
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    schema = tools["forge_howto"].input_schema["properties"]["topic"]
    choices = {v for o in schema.get("anyOf", [schema]) for v in o.get("enum", [])}
    assert "training" in choices
    text = HOWTO["training"]
    for phrase in (
        "signal_source.dpo.beta",
        "signal_source.grpo.kl_coefficient",
        "completion_only",
        "master weights",
        "retention_breach_rule",
        "forge_list_thresholds",
        "forge_list_rerun_candidates",
    ):
        assert phrase in text, phrase
