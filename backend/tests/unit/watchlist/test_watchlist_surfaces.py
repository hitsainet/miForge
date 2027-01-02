"""027's surfaces, read from the LIVE registries (global rule: a capability is not shipped
until a test fails when its wiring is removed). Nothing here imports the tool function."""

from __future__ import annotations

from tests.support.mcp_harness import build_harness, call_tool


def test_the_tool_is_in_the_live_mcp_registry() -> None:
    mcp, _client = build_harness()
    names = {tool.name for tool in mcp._tool_manager.list_tools()}
    assert "forge_get_watchlist_scores" in names


def test_the_tool_reads_the_route_once_with_the_run_id() -> None:
    mcp, client = build_harness()
    call_tool(mcp, "forge_get_watchlist_scores", {"run_id": "run-1"})
    assert [(m, p) for m, p, _ in client.calls] == [("GET", "/runs/run-1/watchlist-scores")]
    assert client.calls[0][2] == {}


def test_the_stop_condition_is_served_by_the_route(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from api.app import create_app

    served = TestClient(create_app()).get("/api/v1/stop-conditions").json()
    names = [entry["condition"] for entry in served["conditions"]]
    assert "watchlist_limit" in names
    assert served["count"] == 6


def test_the_route_names_its_four_parameters_and_the_direction_choices() -> None:
    """Without these the form and forge_list_stop_conditions said it takes no parameters."""
    from fastapi.testclient import TestClient

    from api.app import create_app

    served = TestClient(create_app()).get("/api/v1/stop-conditions").json()
    entry = next(e for e in served["conditions"] if e["condition"] == "watchlist_limit")
    assert entry["required_parameters"] == [
        "concept",
        "bound",
        "direction",
        "consecutive_boundaries",
    ]
    assert entry["choices"] == {"direction": ["above", "below"]}
