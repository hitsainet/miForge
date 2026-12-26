# ruff: noqa: F811  (the ``rig`` fixture and ``world`` come from the fold route tests)
"""``api.v1.endpoints.folds``'s route answers as the contract says (021 FR-021.13; 026 5.3).

The real routes over the fold route tests' rig (a tiny base, scripted sibling reads, the lens
download and the enqueue replaced; the phase scorer and the server status scripted)."""

from __future__ import annotations

from typing import Any

import pytest

from tests.integration.test_fold_routes import TestEquivalencePhaseRoute as _Phases
from tests.integration.test_fold_routes import rig  # noqa: F401
from tests.support.answer_cases import answered, assert_covered, case

ROUTER = "api.v1.endpoints.folds"
FID = "fold_aaaaaaaaaaaa"


@case(ROUTER, "POST /api/v1/folds/plan")
def test_plan(rig: Any) -> None:
    body = answered(
        "POST /api/v1/folds/plan", rig["world"].client.post("/api/v1/folds/plan", json=rig["body"])
    )
    assert body["foldable"] is True and body["pack_id"] is None


@case(ROUTER, "POST /api/v1/folds")
def test_request(rig: Any) -> None:
    body = answered(
        "POST /api/v1/folds", rig["world"].client.post("/api/v1/folds", json=rig["body"])
    )
    assert body["status"] == "accepted" and len(rig["enqueued"]) == 1


@case(ROUTER, "GET /api/v1/folds")
def test_list(rig: Any) -> None:
    _Phases()._rows(rig)
    body = answered("GET /api/v1/folds", rig["world"].client.get("/api/v1/folds"))
    assert body["count"] == 2


@case(ROUTER, "GET /api/v1/folds/{fold_id}")
def test_read(rig: Any) -> None:
    _Phases()._rows(rig)
    body = answered("GET /api/v1/folds/{fold_id}", rig["world"].client.get(f"/api/v1/folds/{FID}"))
    assert body["id"] == FID and body["control"] is not None


@case(ROUTER, "POST /api/v1/folds/{fold_id}/phases/{phase}")
def test_phase(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    phases = _Phases()
    phases._rows(rig)
    status = {"served_identity": {"weights_sha256": "a" * 64, "loaded_at": "t0"}, "profiles": []}
    phases._seams(rig, monkeypatch, status)
    body = answered(
        "POST /api/v1/folds/{fold_id}/phases/{phase}",
        rig["world"].client.post(
            f"/api/v1/folds/{FID}/phases/floor", json={"prompts": _Phases.PROMPTS}
        ),
    )
    assert body["phase"] == "floor"


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
