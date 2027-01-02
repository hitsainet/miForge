"""Feature 025 (FR-025.19; FTASKS 5.3): ``forge_wsp_start_run`` in the LIVE registry carries a
J-Lens start body (its kind's tools and a target weights identity) to its route unchanged, once.
Only the network is replaced."""

from __future__ import annotations

import json

from tests.unit.mcp.test_wsp_thinking_tools import _call, _open_gate, _server, _tools  # noqa: F401

IDENTITY = {"model": "Org/Model", "revision": "a" * 40, "quantization": "BF16"}
BODY = {
    "bundle": {"owner": "miworkbench", "bundle_id": "wsb_layers0001", "bundle_sha256": "b" * 64},
    "kind": "repair",
    "mode": "session",
    "task": "repair the stale layer",
    "endpoint_id": "ep-local",
    "sensitivity": "not_sensitive",
    "primary_sets": ["eval"],
    "observation_tools": ["lens_fidelity"],
    "target_weights_identity": IDENTITY,
}


def test_a_lens_body_reaches_its_route_once_and_unchanged() -> None:
    tool, path = "forge_wsp_start_run", "/api/v1/wsp/runs"
    mcp, seen = _server()
    assert tool in _tools(mcp)
    _call(mcp, tool, {"body": BODY})
    assert [(r.method, r.url.path) for r in seen] == [("POST", path)]
    assert json.loads(seen[0].content) == BODY
