"""``api.v1.endpoints.scoring``'s routes answer as the contract says (021 FR-021.13)."""

from __future__ import annotations

import pytest

from tests.integration.answers import _runs_scenario as scenario
from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import AGENT, World

ROUTER = "api.v1.endpoints.scoring"


@case(ROUTER, "GET /api/v1/providers")
def test_list_providers(world: World) -> None:
    answered("GET /api/v1/providers", world.client.get("/api/v1/providers"))


@case(ROUTER, "POST /api/v1/providers/{name}/check")
def test_check_provider(world: World) -> None:
    """The in-process row bound to the shipped fake model handle (the worker's handle; the API
    process holds no parameters), as ``test_scoring_endpoints.py`` binds it."""
    from providers import registry
    from providers.fakes import FakeModelHandle

    registry.bind_model_handle(FakeModelHandle(answers="hello there"))
    try:
        response = world.client.post("/api/v1/providers/in_process/check", json={"prompt": "p"})
    finally:
        registry.bind_model_handle(None)
    answered("POST /api/v1/providers/{name}/check", response)


@case(ROUTER, "POST /api/v1/runs/{run_id}/evaluate")
def test_evaluate_now(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """As an agent (the gate's pending 202), then as the operator (the evaluation's 200)."""
    key = "POST /api/v1/runs/{run_id}/evaluate"
    operator = scenario.evaluated(world, monkeypatch)
    agent = world.client.post(
        "/api/v1/runs/run-scored/evaluate", json={"kinds": ["test"]}, headers=AGENT
    )
    answered(key, agent, pending=True)
    answered(key, operator)


@case(ROUTER, "GET /api/v1/runs/{run_id}/scores")
def test_run_scores(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    assert scenario.evaluated(world, monkeypatch).status_code == 200
    body = answered(
        "GET /api/v1/runs/{run_id}/scores", world.client.get("/api/v1/runs/run-scored/scores")
    )
    assert body["scores"], body


@case(ROUTER, "GET /api/v1/runs/{run_id}/scores/{step}")
def test_run_scores_at_step(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    assert scenario.evaluated(world, monkeypatch).status_code == 200
    body = answered(
        "GET /api/v1/runs/{run_id}/scores/{step}",
        world.client.get("/api/v1/runs/run-scored/scores/4"),
    )
    assert body["scores"][0]["items"], body


@case(ROUTER, "GET /api/v1/runs/{run_id}/watchlist-scores")
def test_run_watchlist_scores(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Feature 027: one indexed point per concept, stale, as the boundary hook writes it."""
    from datetime import UTC, datetime

    import sqlalchemy as sa

    from training.watchlist.tables import WATCHLIST_SCORES

    assert scenario.evaluated(world, monkeypatch).status_code == 200
    with world.session() as session:
        for index, concept in enumerate((" Paris", " London")):
            session.execute(
                sa.insert(WATCHLIST_SCORES).values(
                    run_id="run-scored",
                    step=4,
                    concept_index=index,
                    concept=concept,
                    score=0.5 * index,
                    scale="lens logit difference",
                    n=8,
                    lens_fresh=False,
                    lens_check="stale",
                    out_of_cadence=False,
                    watchlist_sha256="d" * 64,
                    lens_sha256="e" * 64,
                    created_at=datetime.now(UTC),
                )
            )
        session.commit()
    body = answered(
        "GET /api/v1/runs/{run_id}/watchlist-scores",
        world.client.get("/api/v1/runs/run-scored/watchlist-scores"),
    )
    assert [c["concept"] for c in body["concepts"]] == [" Paris", " London"], body
    assert body["concepts"][0]["points"][0]["lens_fresh"] is False
    assert body["limit"] is None, "this run's definition has no watchlist_limit"

    # 2026-12-24 (defect 5): a definition with a watchlist_limit answers its bound, the concept
    # resolved to the scored series, so the chart can draw it.
    from training import run_log
    from training.tasks import run_log_root

    run_log.append(
        run_log.run_log_path(run_log_root(None), "run-scored"),
        {
            "block": "definition",
            "run_id": "run-scored",
            "step": None,
            "ts": "2026-12-24T05:00:00+00:00",
            "submitted": {},
            "resolved": {
                "stop_conditions": [
                    {"condition": "step_count", "config": {"total": 10}},
                    {
                        "condition": "watchlist_limit",
                        "config": {
                            "concept": " London",
                            "bound": 1.5,
                            "direction": "above",
                            "consecutive_boundaries": 2,
                        },
                    },
                ]
            },
            "definition_sha256": "f" * 64,
        },
    )
    limited = answered(
        "GET /api/v1/runs/{run_id}/watchlist-scores",
        world.client.get("/api/v1/runs/run-scored/watchlist-scores"),
    )
    assert limited["limit"] == {
        "concept": " London",
        "concept_index": 1,
        "bound": 1.5,
        "direction": "above",
        "consecutive_boundaries": 2,
    }


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
