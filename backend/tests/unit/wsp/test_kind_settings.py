"""Feature 034 (FR-034.5; FTDD §6.8 step 1; FTASKS 1.5): every kind's setting is checked at import
AND again at validate and start (``freeze.check_kind_open``), for every kind; ``wsp_mlp_enabled``
is a runtime setting read through ``effective_settings`` and served by the settings answer and
``forge_get_settings``.

Controls (recorded in the 034-M report): M4 (drop ``check_kind_open`` from ``freeze``) turns the
"off after import" tests red; M23 (``kind_enabled`` reads ``wsp_mlp_enabled`` from
``WSPSettings``) turns the import-on test red; RW: the key removed from ``RUNTIME_KEYS`` turns the
settings-answer test red.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from core import runtime_settings
from tests.integration.wsp.mlp_env import MlpEnv, mlp_enabled
from tests.integration.wsp.test_wsp_approvals import AGENT, LOCAL, _endpoint
from tests.support.approval_world import World
from tests.support.approval_world import world as world  # the fixture
from tests.support.wsp_fixtures import enable_wsp
from wsp.settings import get_wsp_settings

ROUTES = ("/api/v1/wsp/runs/validate", "/api/v1/wsp/runs")


class Served:
    def __init__(self, env: MlpEnv, client: TestClient) -> None:
        self.env, self.client = env, client

    def body(self, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
        m = manifest or self.env.manifest
        return {
            "bundle": {
                "owner": "miworkbench",
                "bundle_id": m["bundle_id"],
                "bundle_sha256": m["bundle_sha256"],
            },
            "endpoint_id": "ep-local",
            "kind": "repair",
            "mode": "session",
            "task": "repair the probe",
            "objective": "repair the probe",
            "budgets": {"tokens": 1000},
            "change_limits": {},
            "observation_tools": [],
            "primary_sets": [m["heldout_ref"]["sets"][0]["name"]],
            "sensitivity": m["sensitivity"]["value"],
        }

    def runs(self) -> int:
        with self.env.engine.connect() as conn:
            return int(conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar_one())

    def refused(self, body: dict[str, Any], code: str, status: int) -> None:
        before = self.runs()
        for route in ROUTES:
            for headers in ({}, AGENT):
                r = self.client.post(route, json=body, headers=headers)
                assert r.status_code == status, (route, r.text)
                assert r.json()["error"]["code"] == code, (route, r.text)
        assert self.runs() == before == 0, "a refused start queued a run"


@pytest.fixture()
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Served]:
    from api.app import create_app
    from api.deps import session_dependency
    from db import session as db_session
    from tests.support.jobs import session_for

    runtime_settings.reset()
    env = MlpEnv(tmp_path)
    with mlp_enabled():
        assert env.run()[0] == "imported"
    enable_wsp(monkeypatch)
    monkeypatch.setenv("WSP_BUNDLE_ROOT", str(env.settings.wsp_bundle_root))
    get_wsp_settings.cache_clear()
    with env.engine.begin() as conn:
        _endpoint(conn, "ep-local", LOCAL, "local")
    monkeypatch.setattr(db_session, "_engine", env.engine)
    monkeypatch.setattr(db_session, "_session_factory", None)
    app = create_app()

    def one_session() -> Iterator[Any]:
        with session_for(env.engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    yield Served(env, TestClient(app, raise_server_exceptions=False))
    env.engine.dispose()
    runtime_settings.reset()
    get_wsp_settings.cache_clear()


def _failure(row: dict[str, Any]) -> dict[str, Any]:
    value = row["import_failure"]
    return json.loads(value) if isinstance(value, str) else value


def test_off_the_import_is_refused_and_on_it_is_imported(tmp_path: Path) -> None:
    runtime_settings.reset()
    off = MlpEnv(tmp_path / "off")
    try:
        outcome, row = off.run()
        assert outcome == "failed:wsp_phase_not_enabled"
        assert "WSP_MLP_ENABLED" in _failure(row)["message"]
    finally:
        off.engine.dispose()
    on = MlpEnv(tmp_path / "on")
    try:
        with mlp_enabled():
            outcome, row = on.run()
        assert outcome == "imported" and row["bundle_kind"] == "mlp_probe"
    finally:
        on.engine.dispose()


def test_on_a_run_on_the_imported_mlp_bundle_validates(served: Served) -> None:
    """The positive control for the refusal below: the same body passes while the flag is on."""
    with mlp_enabled():
        r = served.client.post("/api/v1/wsp/runs/validate", json=served.body())
    assert r.status_code == 200, r.text


def test_off_again_validate_and_start_are_refused_with_no_run(served: Served) -> None:
    with mlp_enabled(False):
        served.refused(served.body(), "wsp_phase_not_enabled", 409)


def test_an_sae_bundle_is_refused_at_freeze_once_its_flag_is_off(
    served: Served, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The latent gap 0.5(b): an SAE bundle imported while ``WSP_SAE_ENABLED`` was on ran after it
    was turned off, because freeze re-checked only the J-Lens kinds. The stored row stands for
    such a bundle (the SAE import path is phase 4's)."""
    from wsp.fixture_bundle import seal

    m = json.loads(json.dumps(served.env.manifest))
    m["bundle_kind"], m["bundle_id"] = "sae", "wsb_sae000001"
    seal(m)
    with served.env.engine.begin() as conn:
        row = conn.execute(sa.text("SELECT * FROM mf_wsp_bundles")).mappings().one()
        values = {**dict(row), "bundle_sha256": m["bundle_sha256"], "bundle_id": m["bundle_id"]}
        values.update(bundle_kind="sae", manifest=json.dumps(m))
        # PostgreSQL reads a JSON column back as a dict (parity_device); a raw text INSERT needs it
        # serialised again (SQLite hands back the text).
        values = {k: json.dumps(v) if isinstance(v, dict | list) else v for k, v in values.items()}
        columns = ", ".join(values)
        conn.execute(
            sa.text(f"INSERT INTO mf_wsp_bundles ({columns}) VALUES (:{', :'.join(values)})"),
            values,
        )
    served.refused(served.body(m), "wsp_phase_not_enabled", 409)
    monkeypatch.setenv("WSP_SAE_ENABLED", "true")
    get_wsp_settings.cache_clear()
    r = served.client.post("/api/v1/wsp/runs/validate", json=served.body(m))
    assert r.json().get("error", {}).get("code") != "wsp_phase_not_enabled", r.text


def test_the_key_is_runtime_and_served_by_the_settings_answer_and_forge_get_settings(
    world: World,
) -> None:
    from tests.support.mcp_harness import build_harness, call_tool

    response = world.client.get("/api/v1/settings")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "wsp_mlp_enabled" in body["runtime_keys"]
    entry = body["settings"]["wsp_mlp_enabled"]
    assert entry["value"] is False
    mcp, client = build_harness(response=body)
    answered = call_tool(mcp, "forge_get_settings", {})
    assert len(client.calls) == 1 and client.calls[0][1] == "/settings"
    assert "wsp_mlp_enabled" in json.dumps(answered, default=str)
