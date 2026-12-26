"""``api.v1.endpoints.hf_token``'s routes answer as the contract says (021 FR-021.13; 2026-12-24).

The Hub is faked at the ``huggingface_hub`` module, as ``test_hf_token_setting.py`` does; no real
token is used.
"""

from __future__ import annotations

from tests.integration.test_hf_token_setting import TOKEN, hub_world  # noqa: F401  (fixture)
from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import World

ROUTER = "api.v1.endpoints.hf_token"


@case(ROUTER, "GET /api/v1/hf-token")
def test_status(hub_world: World) -> None:  # noqa: F811
    answered("GET /api/v1/hf-token", hub_world.client.get("/api/v1/hf-token"))


@case(ROUTER, "PUT /api/v1/hf-token")
def test_save(hub_world: World) -> None:  # noqa: F811
    response = hub_world.client.put("/api/v1/hf-token", json={"token": TOKEN})
    body = answered("PUT /api/v1/hf-token", response)
    assert body["source"] == "settings"


@case(ROUTER, "DELETE /api/v1/hf-token")
def test_clear(hub_world: World) -> None:  # noqa: F811
    assert hub_world.client.put("/api/v1/hf-token", json={"token": TOKEN}).status_code == 200
    answered("DELETE /api/v1/hf-token", hub_world.client.delete("/api/v1/hf-token"))


@case(ROUTER, "POST /api/v1/hf-token/test")
def test_test(hub_world: World) -> None:  # noqa: F811
    assert hub_world.client.put("/api/v1/hf-token", json={"token": TOKEN}).status_code == 200
    response = hub_world.client.post(
        "/api/v1/hf-token/test", json={"repos": ["org/open", "org/closed"]}
    )
    answered("POST /api/v1/hf-token/test", response)


@case(ROUTER, "PUT /api/v1/hf-token/test-repos")
def test_set_test_repos(hub_world: World) -> None:  # noqa: F811
    response = hub_world.client.put("/api/v1/hf-token/test-repos", json={"repos": ["org/open"]})
    body = answered("PUT /api/v1/hf-token/test-repos", response)
    assert body["agent_test_repos"]["named"] == ["org/open"]


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
