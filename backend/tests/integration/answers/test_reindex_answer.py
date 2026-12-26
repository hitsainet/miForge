"""``api.v1.endpoints.reindex``'s route answers as the contract says (021 FR-021.13; 2026-12-24).

``POST /reindex`` is gated (destructive): driven as an agent (the gate's pending ``202``) and as
the operator (the reindex's own ``200``).
"""

from __future__ import annotations

from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import AGENT, World

ROUTER = "api.v1.endpoints.reindex"


@case(ROUTER, "POST /api/v1/reindex")
def test_reindex(world: World) -> None:
    key = "POST /api/v1/reindex"
    (world.root / "checkpoints").mkdir(parents=True, exist_ok=True)
    answered(key, world.client.post("/api/v1/reindex", headers=AGENT), pending=True)
    answered(key, world.client.post("/api/v1/reindex"))


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
