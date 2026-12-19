"""``api.v1.endpoints.jlens``'s route answers as the contract says (021 FR-021.13; 024 FR-024.9).

The real route and builder against the scripted miServer (validated against miServer's contract,
``tests/support/fake_miserver_jlens.py``): a known answer with both lists filled, and the unknown
answer of an unconfigured miServer.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from tests.support.answer_cases import answered, assert_covered, case

ROUTER = "api.v1.endpoints.jlens"


@pytest.fixture
def client() -> Iterator[TestClient]:
    from api.app import create_app
    from core.config import reset_settings

    yield TestClient(create_app(), raise_server_exceptions=False)
    reset_settings()


@case(ROUTER, "GET /api/v1/jlens/impact")
def test_jlens_impact(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.support.fake_miserver_jlens import install

    install(monkeypatch)
    body = answered("GET /api/v1/jlens/impact", client.get("/api/v1/jlens/impact"))
    assert body["state"] == "known" and body["watchlists"] and body["profiles"]
    assert body["next_steps"][0]["tool"] == "forge_howto"
    monkeypatch.delenv("MISERVER_BASE_URL")
    from core.config import reset_settings

    reset_settings()
    body = answered("GET /api/v1/jlens/impact", client.get("/api/v1/jlens/impact"))
    assert (body["state"], body["watchlists"]) == ("unknown", None)


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
