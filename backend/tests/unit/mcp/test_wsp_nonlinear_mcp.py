"""Feature 034 (FTASKS 5.3): an ``mlp_probe`` start body through the LIVE MCP registry.

``forge_wsp_validate_run`` and ``forge_wsp_start_run`` carry an MLP start body (its kind's unit
tools) to their routes unchanged, exactly once each; only the network is replaced. The ``wsp``
howto, read through the live ``forge_howto`` tool, holds the "Repair an MLP probe" section, and
every ``forge_`` tool that section names is registered.

034-B (FTASKS 15.3): a ``barrier_probe`` repair body carries ``barrier_objective`` to each route
unchanged, once; the live body description teaches the field; the howto's "Repair a barrier
probe" section names only live tools.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest

from mcp_server.config import MCPSettings
from mcp_server.server import build_server
from tests.support.answer_examples import example_answer
from tests.unit.mcp.test_wsp_thinking_tools import (
    PENDING,
    _call,
    _open_gate,  # noqa: F401  (an autouse fixture, imported to apply here)
    _server,
    _tools,
)

BODY = {
    "bundle": {"owner": "miworkbench", "bundle_id": "wsb_mlp00000001", "bundle_sha256": "c" * 64},
    "kind": "repair",
    "mode": "session",
    "task": "cut false alarms on short rows",
    "objective": "Fewer false alarms.",
    "endpoint_id": "ep-local",
    "sensitivity": "not_sensitive",
    "primary_sets": ["eval"],
    "observation_tools": ["dead_units", "unit_table", "unit_top_rows"],
}


def _answering(status: int, answer: Any) -> tuple[Any, list[httpx.Request]]:
    """The live registry with only the network replaced, answering ``answer`` (in contract)."""
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=answer)

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1", transport=httpx.MockTransport(handler)
    )
    return mcp, seen


@pytest.mark.parametrize(
    ("tool", "path", "status", "answer"),
    [
        (
            "forge_wsp_validate_run",
            "/api/v1/wsp/runs/validate",
            200,
            example_answer("POST /api/v1/wsp/runs/validate"),
        ),
        ("forge_wsp_start_run", "/api/v1/wsp/runs", 202, PENDING),
    ],
)
def test_an_mlp_body_reaches_its_route_once_and_unchanged(
    tool: str, path: str, status: int, answer: Any
) -> None:
    mcp, seen = _answering(status, answer)
    assert tool in _tools(mcp)
    _call(mcp, tool, {"body": BODY})
    assert [(r.method, r.url.path) for r in seen] == [("POST", path)]
    assert json.loads(seen[0].content) == BODY


def _howto_wsp(mcp: object) -> str:
    result = _call(mcp, "forge_howto", {"topic": "wsp"})
    return json.dumps(result, default=str)


def test_the_wsp_howto_has_the_mlp_section_naming_only_live_tools() -> None:
    mcp, _ = _server()
    text = _howto_wsp(mcp)
    start = text.find("Repair an MLP probe")
    assert start >= 0, "the wsp howto has no 'Repair an MLP probe' section"
    end = text.find("never a partial pass.", start)
    assert end > start, "the MLP section has lost its closing sentence"
    section = text[start:end]
    for word in ("WSP_MLP_ENABLED", "off by default", "mlp_refit", "unit_table", "dead_units"):
        assert word in section, word
    named = set(re.findall(r"\bforge_[a-z_]+", section))
    assert {"forge_wsp_validate_run", "forge_wsp_start_run", "forge_wsp_get_run"} <= named
    missing = sorted(named - set(_tools(mcp)))
    assert not missing, f"the MLP section names tools the live server lacks: {missing}"


# ---- 034-B (FTASKS 15.3): the barrier start body and the barrier howto section ----------------

#: A barrier repair body: the kind's own tools and its declared objective (FR-034.24).
BARRIER_BODY = {
    "bundle": {"owner": "miworkbench", "bundle_id": "wsb_barrier0001", "bundle_sha256": "d" * 64},
    "kind": "repair",
    "mode": "session",
    "task": "cover the unsafe rows the parent misses without new false fires",
    "objective": "More coverage, no new false fires.",
    "endpoint_id": "ep-local",
    "sensitivity": "not_sensitive",
    "primary_sets": ["eval"],
    "observation_tools": ["barrier_cover", "barrier_rates", "unit_table"],
    "barrier_objective": "more_coverage",
}


@pytest.mark.parametrize(
    ("tool", "path", "status", "answer"),
    [
        (
            "forge_wsp_validate_run",
            "/api/v1/wsp/runs/validate",
            200,
            example_answer("POST /api/v1/wsp/runs/validate"),
        ),
        ("forge_wsp_start_run", "/api/v1/wsp/runs", 202, PENDING),
    ],
)
def test_a_barrier_body_carries_its_objective_to_its_route_once(
    tool: str, path: str, status: int, answer: Any
) -> None:
    mcp, seen = _answering(status, answer)
    _call(mcp, tool, {"body": BARRIER_BODY})
    assert [(r.method, r.url.path) for r in seen] == [("POST", path)]
    sent = json.loads(seen[0].content)
    assert sent == BARRIER_BODY
    assert sent["barrier_objective"] == "more_coverage"


def _names(word: str, text: str) -> bool:
    """``word`` as a whole name in ``text`` (``barrier_objective`` is not found inside
    ``wsp_barrier_objective_required``)."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text) is not None


@pytest.mark.parametrize("tool", ["forge_wsp_validate_run", "forge_wsp_start_run"])
def test_the_start_body_text_teaches_barrier_objective(tool: str) -> None:
    """The live tool's body description (what an agent reads in tools/list) names the field, both
    values, the refusal when it is missing and the code on any other kind."""
    mcp, _ = _server()
    description = _tools(mcp)[tool].parameters["properties"]["body"]["description"]
    assert "barrier_objective (fewer_false_fires | more_coverage)" in description
    for word in ("barrier_objective", "wsp_barrier_objective_required", "validation_failed"):
        assert _names(word, description), word


def test_the_wsp_howto_has_the_barrier_section_naming_only_live_tools() -> None:
    mcp, _ = _server()
    text = _howto_wsp(mcp)
    start = text.find("Repair a barrier probe")
    assert start >= 0, "the wsp howto has no 'Repair a barrier probe' section"
    end = text.find("A WSP run never arms a barrier", start)
    assert end > start, "the barrier section has lost its closing sentence"
    section = text[start:end]
    for word in (
        "WSP_BARRIER_ENABLED",
        "off by default",
        "structural bar",
        "never re-cut",
        "barrier_objective",
        "fewer_false_fires",
        "more_coverage",
        "wsp_barrier_objective_required",
        "wsp_operation_not_supported_for_kind",
        "wsp_barrier_coverage_set_missing",
        "wsp_barrier_external_refused",
        "wsp_barrier_disabled",
        "barrier_rates",
        "margin_quantiles",
        "barrier_cover",
        "rows_lost",
        "regressed",
    ):
        assert _names(word, section), word
    # The section offers only the merges a bundle may carry (D50b: ``lse``; found 2026-12-30 still
    # offering ``min``, which the import refuses).
    from wsp.weight_ops.evaluator import MERGES

    for merge in ("lse", "min"):
        assert _names(merge, section) == (merge in MERGES), merge
    named = set(re.findall(r"\bforge_[a-z_]+", section))
    assert {
        "forge_wsp_import_bundle",
        "forge_wsp_validate_run",
        "forge_wsp_start_run",
        "forge_wsp_get_run",
        "forge_wsp_get_candidate_verdict",
    } <= named
    missing = sorted(named - set(_tools(mcp)))
    assert not missing, f"the barrier section names tools the live server lacks: {missing}"
