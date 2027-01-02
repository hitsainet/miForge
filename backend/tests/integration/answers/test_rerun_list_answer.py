"""``api.v1.endpoints.rerun_list``'s route answers as the contract says (021 FR-021.13; 028)."""

from __future__ import annotations

from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import World

ROUTER = "api.v1.endpoints.rerun_list"


@case(ROUTER, "GET /api/v1/rerun-list")
def test_rerun_list(world: World) -> None:
    """One pre-028 run stopped by its retention floor: listed under R5, every field present."""
    import datetime as dt

    from sqlalchemy.orm import Session

    from models.run import Run

    with Session(world.engine) as session:
        session.add(
            Run(
                id="run-floor",
                status="completed",
                run_type="change",
                stop_reason="retention_floor",
                finished_at=dt.datetime(2026, 12, 1, tzinfo=dt.UTC),
            )
        )
        session.commit()
    response = world.client.get("/api/v1/rerun-list")
    answered("GET /api/v1/rerun-list", response)
    assert [(i["id"], [r["rule"] for r in i["rules"]]) for i in response.json()["items"]] == [
        ("run-floor", ["R5"])
    ]


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
