"""``jlens_impact`` on attach approvals and its route, with a scripted miServer
(024 FR-024.9, task 8.5; FTID IC-4).

The scripted miServer's answers are validated against miServer's contract before they are served
(``tests/support/fake_miserver_jlens.py``). An agent files an attach through the real routes; the
stored approval names both armed watchlists and the active profile (payload asserted), and
``GET /api/v1/jlens/impact`` answers the same block. An unreachable miServer reads ``unknown`` and
the approval is still filed.

Controls (024 build record): M8 the ``jlens_impact`` line removed from ``summarise_submit``; M9 the
builder raising on an unreachable miServer.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from tests.support.approval_world import AGENT, World, definition, submit_body
from tests.support.fake_miserver_jlens import SHA_A, SHA_B, ScriptedMiServer, install

WATCHLISTS = [
    {"id": "wl-1", "name": "refusals", "lens_slug": "llama-a", "lens_sha256": SHA_A},
    {"id": "wl-2", "name": "deception", "lens_slug": "llama-b", "lens_sha256": SHA_B},
]
PROFILES = [
    {
        "id": "pr-1",
        "name": "swap-honesty",
        "primitive": "coordinate_swap",
        "lens_slug": "llama-b",
        "lens_sha256": SHA_B,
    }
]


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    yield
    from core.config import reset_settings

    reset_settings()


def _without_time(block: dict[str, Any]) -> dict[str, Any]:
    out = dict(block)
    assert isinstance(out.pop("observed_at"), str)
    return out


KNOWN = {
    "state": "known",
    "reason": None,
    "watchlists": WATCHLISTS,
    "profiles": PROFILES,
    "sentence": "These will be marked stale when the first changed weight is served.",
    "next_steps": [
        {
            "tool": "forge_howto",
            "args": {"topic": "jlens"},
            "why": "What to check in miServer and miWorkbench before you report a lens result "
            "after this.",
        }
    ],
}


def _filed(world: World, response: Any) -> dict[str, Any]:
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["action"] == "hotupdate_attach" and body["status"] == "pending", body
    stored = world.client.get(f"/api/v1/approvals/{body['approval_id']}")
    assert stored.status_code == 200, stored.text
    assert stored.json()["summary"] == body["summary"]
    return dict(body["summary"])


def test_attach_names_both(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch)
    summary = _filed(
        world, world.client.post("/api/v1/runs", json=submit_body(mode="attach"), headers=AGENT)
    )
    assert _without_time(summary["jlens_impact"]) == KNOWN
    assert fake.paths() == [("GET", "/api/jlens/status")]


def test_define_names_both(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)
    summary = _filed(
        world,
        world.client.post("/api/v1/runs/define", json=definition(mode="attach"), headers=AGENT),
    )
    assert _without_time(summary["jlens_impact"]) == KNOWN


def test_a_load_run_carries_no_impact(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch)
    response = world.client.post("/api/v1/runs/define", json=definition(), headers=AGENT)
    assert response.status_code == 202, response.text
    assert "jlens_impact" not in response.json()["summary"]
    assert fake.requests == []


def test_the_route_answers_the_same_block(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch)
    response = world.client.get("/api/v1/jlens/impact")
    assert response.status_code == 200, response.text
    assert _without_time(response.json()) == KNOWN
    assert fake.paths() == [("GET", "/api/jlens/status")]


def test_unreachable_still_files(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, ScriptedMiServer(down=True))
    summary = _filed(
        world, world.client.post("/api/v1/runs", json=submit_body(mode="attach"), headers=AGENT)
    )
    block = summary["jlens_impact"]
    assert block["state"] == "unknown" and block["reason"] == "miserver_unreachable"
    assert block["watchlists"] is None and block["profiles"] is None
    assert block["sentence"].startswith(
        "miForge could not read miServer's J-Lens state: miserver_unreachable."
    )


def test_unset_reads_not_configured(world: World) -> None:
    response = world.client.get("/api/v1/jlens/impact")
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["state"], body["reason"]) == ("unknown", "miserver_not_configured")


def test_an_unvendored_contract_reads_unknown_and_makes_no_call(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Today's production state until 024 task 9.2: no miServer J-Lens route in the contract."""
    from clients import miserver

    fake = install(monkeypatch)
    monkeypatch.setattr(miserver, "contract", lambda: {"responses": {}, "$defs": {}})
    body = world.client.get("/api/v1/jlens/impact").json()
    assert (body["state"], body["reason"]) == ("unknown", "miserver_contract_invalid")
    assert fake.requests == []
