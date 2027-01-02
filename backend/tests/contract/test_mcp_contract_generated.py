"""G4 (FR-012.20, MR-13): ``docs/mcp-contract.md`` is what the LIVE registry generates.

A stale file fails here; regenerating it is the fix. And each row's route agrees with the
ledger, so a generator that read a tool body wrongly cannot launder the error into the file.

The public mirror KEEPS this file (``sync-to-clean.yml`` exempts it beside ``docs/schemas/``),
so it is a hard failure when absent - pinned below against the workflow itself, because a
guard reading a file the mirror strips would turn the mirror's build red and block the image.
"""

from __future__ import annotations

import re
from pathlib import Path

from mcp_server.contract import CONTRACT_PATH, collect, generate_contract
from tests.support.mcp_ledger import EXPECTED_CALLS, EXPECTED_SEQUENCES, full, template_matches

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNC = REPO_ROOT / ".github" / "workflows" / "sync-to-clean.yml"


def test_the_contract_is_current() -> None:
    assert CONTRACT_PATH.is_file(), f"{CONTRACT_PATH} is missing; regenerate it"
    assert CONTRACT_PATH.read_text(encoding="utf-8") == generate_contract(), (
        "docs/mcp-contract.md differs from the live registry. Regenerate: cd backend/src && "
        'python -c "from mcp_server.contract import write_contract; write_contract()"'
    )


def test_every_row_names_the_route_the_ledger_names() -> None:
    rows = {row["name"]: row for rows in collect().values() for row in rows}
    assert len(rows) >= 80
    for tool, (method, path, _a, _r, _c) in EXPECTED_CALLS.items():
        endpoints = rows[tool]["endpoints"]
        assert len(endpoints) == 1, (tool, endpoints)
        row_method, row_template = endpoints[0].split(" ", 1)
        assert row_method == method, (tool, endpoints)
        assert template_matches(row_template, full(path)), (tool, row_template, path)


def test_a_sequence_tools_row_names_every_route_its_sequences_call() -> None:
    """ENH-014 PW4: forge_wsp_patch's row lists the lineage read, the two patch files and both
    POSTs - every route a sequence of the ledger calls, and nothing else."""
    rows = {row["name"]: row for rows in collect().values() for row in rows}
    tools = {row[0] for row in EXPECTED_SEQUENCES.values()}
    assert tools, "no sequence tool: this test would assert nothing"
    for tool in tools:
        endpoints = rows[tool]["endpoints"]
        called = {
            (method, path)
            for name, _a, _s, calls, _c in EXPECTED_SEQUENCES.values()
            if name == tool
            for method, path, _p in calls
        }
        matched = {
            (method, path)
            for method, path in called
            for endpoint in endpoints
            if endpoint.split(" ", 1)[0] == method
            and template_matches(endpoint.split(" ", 1)[1].replace("{cid}", "{x}"), full(path))
        }
        assert matched == called, (tool, endpoints, called - matched)
        unused = [
            endpoint
            for endpoint in endpoints
            if not any(
                endpoint.split(" ", 1)[0] == method
                and template_matches(endpoint.split(" ", 1)[1].replace("{cid}", "{x}"), full(path))
                for method, path in called
            )
        ]
        assert not unused, (tool, unused)


def test_the_mirror_keeps_the_contract() -> None:
    text = SYNC.read_text()
    (line,) = [each for each in text.splitlines() if "find docs/" in each]
    assert "! -name schemas" in line, "the scan read the wrong line"
    assert re.search(
        r"! -name mcp-contract\.md\b", line
    ), "sync-to-clean.yml strips docs/mcp-contract.md from the mirror, where this test runs"


def test_the_contract_carries_nothing_the_manual_refuses_to_publish() -> None:
    """The manual publishes this file as its MCP tool page, and
    ``manual/scripts/check-published.mjs`` fails the build for any ``forbidden`` rule in
    ``manual/publish-rules.json``. The generated
    contract must pass every rule BEFORE the manual's sync strips anything, so a planning id in
    the generator's header or in a tool text is red here, in the backend suite, rather than only
    in ``manual-ci.yml`` after a push (R3 review fix OR3-017-1, 2026-11-16: "; feature 017" in
    the header turned the manual build red at both 017 heads)."""
    import json

    rules = json.loads((REPO_ROOT / "manual" / "publish-rules.json").read_text("utf-8"))
    contract = generate_contract()
    assert rules["forbidden"], "no rules read"
    hits = []
    for rule in rules["forbidden"]:
        flags = re.IGNORECASE if "i" in rule.get("flags", "") else 0
        for match in re.finditer(rule["pattern"], contract, flags):
            hits.append((rule["id"], match.group(0)))
    assert hits == [], f"the generated contract carries what the manual refuses: {hits}"


def test_the_contract_is_valid_mdx_for_the_manual() -> None:
    """Train PW4 review: the manual renders this file as MDX (``sync-mcp-contract``), where a void
    tag must close itself. ``forge_wsp_patch`` was the first tool with several routes, and its
    ``<br>`` joiner failed the manual's build (manual-ci). The joiner is ``<br />``."""
    text = CONTRACT_PATH.read_text("utf-8")
    assert "<br />" in text, "no multi-route tool: this test sees nothing"
    assert "<br>" not in text


def test_forge_import_part_names_its_accepted_sources_and_wait() -> None:
    """Debt 2026-12-26 item 3, read off the LIVE registry: the tool names the values
    ``acquire.PATHS`` accepts and that an import queues unless ``wait``."""
    import asyncio

    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server
    from services.parts.acquire import PATHS

    mcp, _ = build_server(MCPSettings(auth_token="contract-test"))
    (tool,) = [t for t in asyncio.run(mcp.list_tools()) if t.name == "forge_import_part"]
    text = (tool.description or "") + str(tool.input_schema)
    for source in PATHS:
        assert f"'{source}'" in text, source
    assert "queues" in text.lower() and "wait" in (tool.description or "")
    assert "runs at once" not in text and "from a directory or miDataworks" not in text
