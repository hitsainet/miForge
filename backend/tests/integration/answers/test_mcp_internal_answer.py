"""``api.mcp_internal``'s routes answer as the contract says (021 FR-021.13; feature 023)."""

from __future__ import annotations

from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import World

ROUTER = "api.mcp_internal"


@case(ROUTER, "POST /internal/mcp-auth/introspect")
def test_introspect(world: World) -> None:
    answered(
        "POST /internal/mcp-auth/introspect",
        world.client.post("/internal/mcp-auth/introspect", json={"token_sha256": "0" * 64}),
    )


@case(ROUTER, "POST /internal/mcp-auth/legacy-uses", "GET /internal/mcp-auth/legacy")
def test_legacy_uses_and_health(world: World) -> None:
    use = {
        "source_address": "198.51.100.1",
        "user_agent": "t",
        "count": 2,
        "first_used_at": "2026-12-01T00:00:00+00:00",
        "last_used_at": "2026-12-01T00:01:00+00:00",
    }
    answered(
        "POST /internal/mcp-auth/legacy-uses",
        world.client.post("/internal/mcp-auth/legacy-uses", json={"uses": [use]}),
    )
    answered("GET /internal/mcp-auth/legacy", world.client.get("/internal/mcp-auth/legacy"))


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
