"""An agent never reads a client-connection request (feature 023; ENH-015 FR-8, BR-10): the
approval list drops ``mcp_client_connect`` rows for an agent caller and a read of one answers
``approval_not_found``, while the operator sees both. The decision routes refuse an agent for
every action (the conformance case ``agent-decision-refused``)."""

from __future__ import annotations

from typing import Any

from services import approval_service
from tests.support.approval_world import AGENT, World


def _file(world: World, action: str) -> str:
    with world.session() as session:
        approval = approval_service.create_pending(
            session,
            action=action,
            executor_key="services.mcp_auth.service.grant_request",
            payload={"request_id": "mar_x"},
            requested_by="client:mfg_cl_AAAAAAAAAAAAAAAAAAAAAA",
            summary={"client_name": "Codex", "source_address": "203.0.113.7"},
        )
        return str(approval.id)


def _ids(answer: Any) -> list[str]:
    return [a["approval_id"] for a in answer.json()["approvals"]]


def test_an_agent_never_lists_or_reads_a_client_connection(world: World) -> None:
    connection = _file(world, "mcp_client_connect")
    other = _file(world, "config_write")
    assert sorted(_ids(world.client.get("/api/v1/approvals"))) == sorted([connection, other])
    assert _ids(world.client.get("/api/v1/approvals", headers=AGENT)) == [other]
    assert world.client.get(f"/api/v1/approvals/{connection}").status_code == 200
    hidden = world.client.get(f"/api/v1/approvals/{connection}", headers=AGENT)
    assert hidden.status_code == 404 and hidden.json()["error"]["code"] == "approval_not_found"
    assert world.client.get(f"/api/v1/approvals/{other}", headers=AGENT).status_code == 200


def test_the_agents_limit_counts_only_what_it_may_see(world: World) -> None:
    """The filter is in the query, so an agent's ``limit`` is never eaten by hidden rows."""
    other = _file(world, "config_write")
    for _ in range(3):
        _file(world, "mcp_client_connect")
    answer = world.client.get("/api/v1/approvals", params={"limit": 1}, headers=AGENT)
    assert _ids(answer) == [other]
