"""``api.v1.endpoints.mcp_clients``' routes answer as the contract says (021 FR-021.13)."""

from __future__ import annotations

from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import World

ROUTER = "api.v1.endpoints.mcp_clients"


@case(
    ROUTER,
    "POST /api/v1/mcp-clients/keys",
    "GET /api/v1/mcp-clients",
    "POST /api/v1/mcp-clients/{client_id}/revoke",
)
def test_issue_list_revoke(world: World) -> None:
    issued = answered(
        "POST /api/v1/mcp-clients/keys",
        world.client.post("/api/v1/mcp-clients/keys", json={"client_name": "Old client"}),
    )
    answered("GET /api/v1/mcp-clients", world.client.get("/api/v1/mcp-clients"))
    answered(
        "POST /api/v1/mcp-clients/{client_id}/revoke",
        world.client.post(f"/api/v1/mcp-clients/{issued['client_id']}/revoke"),
    )


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
