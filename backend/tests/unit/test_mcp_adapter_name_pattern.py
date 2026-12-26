"""The adapter-name argument accepts a commit-pinned base (``@``) and still refuses traversal.

Reads the LIVE tool schema from the registered server, not the module constant, so a tool that
stops using the pattern (or a pattern that drops ``@``) goes red.
"""

from __future__ import annotations

import re

import pytest

REAL = (
    "local:llama-3.1-8b-instruct-base-0e9e39f2@94aa9e835e2d7636:import-llama-3-1-8b-instruct-"
    "base-0e9e39f2-94aa9e835e2d:step-0:llama-adapter-027-7-2c:adapter-20"
)


def _schema_pattern(tool_name: str, arg: str) -> str:
    import asyncio

    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    return tools[tool_name].input_schema["properties"][arg]["pattern"]


@pytest.mark.parametrize(("tool", "arg"), [("forge_merge_adapter", "name")])
def test_a_commit_pinned_adapter_name_is_accepted(tool: str, arg: str) -> None:
    assert re.fullmatch(_schema_pattern(tool, arg), REAL)


@pytest.mark.parametrize("bad", ["../etc", "a/../b", "/abs", "a/b/c"])
def test_traversal_is_still_refused(bad: str) -> None:
    assert not re.fullmatch(_schema_pattern("forge_merge_adapter", "name"), bad)
