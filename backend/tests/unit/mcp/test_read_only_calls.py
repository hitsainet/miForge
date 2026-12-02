"""A read-only tool's calls are reads (FR-017.14; 017-D12).

Each tool the LIVE registry marks ``readOnlyHint: true`` is replayed through the recording
client with its ledger arguments. Every call it makes must be a ``GET`` or one of the seven
``READ_ONLY_ROUTES``, each of which ``tests/integration/test_read_only_routes_write_nothing.py``
proves writes nothing. So a read-only claim rests on the calls the tool really makes, not on its
name or a hand list.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mcp_server.config import MCPSettings
from mcp_server.server import build_server
from tests.support.mcp_harness import build_harness, call_tool
from tests.support.mcp_ledger import (
    CALLER_ASSERTION_EXEMPT,
    EXPECTED_CALLS,
    EXPECTED_SEQUENCES,
    READ_ONLY_ROUTES,
    full,
    ledger_calls,
    template_matches,
)


def _read_only_tools() -> list[str]:
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    return sorted(
        t.name
        for t in asyncio.run(mcp.list_tools())
        if t.annotations is not None and t.annotations.read_only_hint
    )


def _listed(method: str, path: str) -> set[tuple[str, str]]:
    """The ``READ_ONLY_ROUTES`` entries this concrete call matches."""
    return {
        (m, template)
        for m, template in READ_ONLY_ROUTES
        if method == m and template_matches(template.replace("{}", "{x}"), full(path))
    }


def test_every_read_only_tools_calls_are_reads() -> None:
    tools = _read_only_tools()
    replayed = 0
    offenders: dict[str, list[tuple[str, str]]] = {}
    # ENH-014 PW4: a sequence tool is replayed once per sequence, with its scripted answers.
    runs: list[tuple[str, dict[str, Any], dict[tuple[str, str], Any]]] = []
    for tool in tools:
        if tool in CALLER_ASSERTION_EXEMPT:
            continue
        if tool in EXPECTED_CALLS:
            runs.append((tool, dict(EXPECTED_CALLS[tool][2]), {}))
        runs.extend((t, dict(a), s) for t, a, s, _c, _k in EXPECTED_SEQUENCES.values() if t == tool)
    for tool, arguments, script in runs:
        mcp, client = build_harness()
        client.script = dict(script)
        call_tool(mcp, tool, arguments)
        assert client.calls, tool  # it made its call
        replayed += 1
        bad = [
            (method, path)
            for method, path, _ in client.calls
            if method != "GET" and not _listed(method, path)
        ]
        if bad:
            offenders[tool] = bad
    # 60 read-only tools, forge_howto makes no call; plus ENH-014 PW4's inspect and the patch
    # tool's two sequences.
    assert replayed >= 61, replayed
    assert not offenders, offenders


def test_the_listed_routes_are_each_called_by_a_read_only_tool() -> None:
    """A route listed here that no read-only tool calls is a stale exemption."""
    tools = set(_read_only_tools())
    used: set[tuple[str, str]] = set()
    for tool in tools:
        for method, path, _payload in ledger_calls(tool):
            if method != "GET":
                used |= _listed(method, path)
    assert used == set(READ_ONLY_ROUTES)
    # Six (017), plus POST /wsp/runs/validate (forge_wsp_validate_run, 2026-11-26), plus ENH-014
    # PW4's inspect, verify and stack.
    assert len(READ_ONLY_ROUTES) == 10
