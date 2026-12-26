"""``api.mcp_oauth``'s routes answer as the contract says (021 FR-021.13; feature 023).

Review 2026-12-01: the builder's T1 never ran the whole tree, where
``test_all_routers_have_a_module`` was red on this router and the two below."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from typing import Any

import pytest

from api import mcp_oauth
from services.mcp_auth.origins import parse
from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import World

ROUTER = "api.mcp_oauth"
ORIGIN = "https://mcp-forge.test"
HOST = {"Host": "mcp-forge.test"}
REDIRECT = "http://127.0.0.1:53682/callback"


@pytest.fixture
def oauth(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    table = parse(json.dumps({ORIGIN: ["mcp-forge.test"]}))
    monkeypatch.setattr(mcp_oauth, "origin_table", lambda: table)
    return world


def _register(world: World) -> Any:
    return world.client.post("/register", json={"redirect_uris": [REDIRECT]}, headers=HOST)


def _authorize(world: World, client_id: str, challenge: str) -> Any:
    params = {
        "client_id": client_id,
        "redirect_uri": REDIRECT,
        "response_type": "code",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": "s",
    }
    return world.client.get(
        "/authorize", params=params, headers={**HOST, "Accept": "application/json"}
    )


def _grant(world: World) -> dict[str, Any]:
    verifier = secrets.token_urlsafe(48)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    )
    client_id = _register(world).json()["client_id"]
    pending = _authorize(world, client_id, challenge).json()
    assert (
        world.client.post(f"/api/v1/approvals/{pending['approval_id']}/approve").status_code == 200
    )
    moved = world.client.get(
        "/authorize/continue",
        params={"handle": pending["handle"]},
        headers=HOST,
        follow_redirects=False,
    )
    code = moved.headers["location"].split("code=")[1].split("&")[0]
    token = world.client.post(
        "/token",
        data={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": REDIRECT,
            "code_verifier": verifier,
        },
        headers=HOST,
    )
    return {"client_id": client_id, "token": token, "handle": pending["handle"]}


@case(ROUTER, "GET /.well-known/oauth-authorization-server")
def test_metadata(oauth: World) -> None:
    answered(
        "GET /.well-known/oauth-authorization-server",
        oauth.client.get("/.well-known/oauth-authorization-server", headers=HOST),
    )


@case(ROUTER, "POST /register")
def test_register(oauth: World) -> None:
    answered("POST /register", _register(oauth))


@case(ROUTER, "GET /authorize", "GET /authorize/status")
def test_authorize_and_status(oauth: World) -> None:
    client_id = _register(oauth).json()["client_id"]
    pending = answered("GET /authorize", _authorize(oauth, client_id, "A" * 43))
    answered(
        "GET /authorize/status",
        oauth.client.get("/authorize/status", params={"handle": pending["handle"]}, headers=HOST),
    )


@case(ROUTER, "POST /token", "POST /revoke")
def test_token_and_revoke(oauth: World) -> None:
    grant = _grant(oauth)
    tokens = answered("POST /token", grant["token"])
    answered(
        "POST /revoke",
        oauth.client.post(
            "/revoke",
            data={"token": tokens["refresh_token"], "client_id": grant["client_id"]},
            headers=HOST,
        ),
    )


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
