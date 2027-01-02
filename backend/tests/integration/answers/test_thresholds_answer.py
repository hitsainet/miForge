"""``api.v1.endpoints.thresholds``'s route answers as the contract says (021 FR-021.13; 028)."""

from __future__ import annotations

from core import thresholds
from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import World

ROUTER = "api.v1.endpoints.thresholds"


@case(ROUTER, "GET /api/v1/thresholds")
def test_thresholds(world: World) -> None:
    """The whole register, every field present, in register order."""
    response = world.client.get("/api/v1/thresholds")
    answered("GET /api/v1/thresholds", response)
    assert [i["name"] for i in response.json()["items"]] == [t.name for t in thresholds.REGISTER]


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
