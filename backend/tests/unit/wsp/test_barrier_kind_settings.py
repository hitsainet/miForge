"""Feature 034-B (FR-034.20, .24; FTDD 6.8; FTASKS 11.4, 12.2, 12.6): ``wsp_barrier_enabled`` is
a runtime setting read through ``effective_settings`` at import AND again at validate and start;
a barrier ``repair`` declares ``barrier_objective`` (frozen into the request); ``create`` on a
barrier is refused by the provider's per-kind table. Every refusal here queues no run.

Controls (recorded in the 034-B kind report): RW the key removed from ``core.config.RUNTIME_KEYS``
turns the settings-answer test red; RW the key removed from ``bundles.RUNTIME_KIND_FLAGS`` turns
the import-on test red; RW the ``barrier_objective_of`` call removed from ``freeze`` turns the
missing-objective test red.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from api.app import status_for
from core import runtime_settings
from tests.integration.wsp.barrier_env import BarrierEnv, barrier_enabled
from tests.integration.wsp.test_wsp_approvals import AGENT, LOCAL, _endpoint
from tests.support.approval_world import World
from tests.support.approval_world import world as world  # the fixture
from tests.support.wsp_fixtures import enable_wsp
from tests.unit.wsp.test_kind_settings import Served
from tests.unit.wsp.test_kind_settings import served as served  # the MLP fixture
from wsp.settings import get_wsp_settings

ROUTES = ("/api/v1/wsp/runs/validate", "/api/v1/wsp/runs")


class BarrierServed:
    def __init__(self, env: BarrierEnv, client: TestClient) -> None:
        self.env, self.client = env, client

    def body(self, **overrides: Any) -> dict[str, Any]:
        m = self.env.manifest
        out = {
            "bundle": {
                "owner": "miworkbench",
                "bundle_id": m["bundle_id"],
                "bundle_sha256": m["bundle_sha256"],
            },
            "endpoint_id": "ep-local",
            "kind": "repair",
            "mode": "session",
            "task": "repair the barrier",
            "objective": "repair the barrier",
            "budgets": {"tokens": 1000},
            "change_limits": {},
            "observation_tools": [],
            "primary_sets": ["eval"],
            "sensitivity": m["sensitivity"]["value"],
            "barrier_objective": "fewer_false_fires",
        }
        out.update(overrides)
        return {k: v for k, v in out.items() if v is not None}

    def runs(self) -> int:
        with self.env.engine.connect() as conn:
            return int(conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar_one())

    def validate(self, body: dict[str, Any]) -> Any:
        return self.client.post("/api/v1/wsp/runs/validate", json=body)

    def refused(self, body: dict[str, Any], code: str) -> dict[str, Any]:
        before = self.runs()
        error: dict[str, Any] = {}
        for route in ROUTES:
            for headers in ({}, AGENT):
                r = self.client.post(route, json=body, headers=headers)
                assert r.status_code == status_for(code), (route, r.text)
                error = r.json()["error"]
                assert error["code"] == code, (route, r.text)
        assert self.runs() == before == 0, "a refused start queued a run"
        return error


@pytest.fixture()
def barrier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[BarrierServed]:
    from api.app import create_app
    from api.deps import session_dependency
    from db import session as db_session
    from tests.support.jobs import session_for

    runtime_settings.reset()
    env = BarrierEnv(tmp_path)
    with barrier_enabled():
        outcome, row = env.run()
        assert outcome == "imported", row.get("import_failure")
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
    yield BarrierServed(env, TestClient(app, raise_server_exceptions=False))
    env.engine.dispose()
    runtime_settings.reset()
    get_wsp_settings.cache_clear()


def _failure(row: dict[str, Any]) -> dict[str, Any]:
    value = row["import_failure"]
    return json.loads(value) if isinstance(value, str) else value


# ---------------------------------------------------------------------- 11.4: the setting


def test_off_the_import_is_refused_and_on_it_is_imported(tmp_path: Path) -> None:
    runtime_settings.reset()
    off = BarrierEnv(tmp_path / "off")
    try:
        outcome, row = off.run()
        assert outcome == "failed:wsp_phase_not_enabled"
        assert "WSP_BARRIER_ENABLED" in _failure(row)["message"]
    finally:
        off.engine.dispose()
    on = BarrierEnv(tmp_path / "on")
    try:
        with barrier_enabled():
            outcome, row = on.run()
        assert outcome == "imported", _failure(row)
        assert row["bundle_kind"] == "barrier_probe"
    finally:
        on.engine.dispose()


def test_on_a_barrier_repair_validates_and_freezes_its_objective(barrier: BarrierServed) -> None:
    """12.2: the frozen request carries the objective; it moves the request's digest."""
    with barrier_enabled():
        first = barrier.validate(barrier.body())
        other = barrier.validate(barrier.body(barrier_objective="more_coverage"))
    assert first.status_code == 200, first.text
    assert first.json()["request"]["barrier_objective"] == "fewer_false_fires"
    assert other.json()["request"]["barrier_objective"] == "more_coverage"
    assert first.json()["request_sha256"] != other.json()["request_sha256"]


def test_off_again_validate_and_start_are_refused_with_no_run(barrier: BarrierServed) -> None:
    with barrier_enabled(False):
        error = barrier.refused(barrier.body(), "wsp_phase_not_enabled")
    assert "WSP_BARRIER_ENABLED" in error["message"]


def test_on_off_on_follows_the_setting_at_each_call(barrier: BarrierServed) -> None:
    for on, status in ((True, 200), (False, 409), (True, 200)):
        with barrier_enabled(on):
            r = barrier.validate(barrier.body())
        assert r.status_code == status, (on, r.text)
    assert barrier.runs() == 0


def test_the_key_is_runtime_and_served_by_the_settings_answer_and_forge_get_settings(
    world: World,
) -> None:
    from tests.support.mcp_harness import build_harness, call_tool

    response = world.client.get("/api/v1/settings")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "wsp_barrier_enabled" in body["runtime_keys"]
    entry = body["settings"]["wsp_barrier_enabled"]
    assert entry["value"] is False
    mcp, client = build_harness(response=body)
    answered = call_tool(mcp, "forge_get_settings", {})
    assert len(client.calls) == 1 and client.calls[0][1] == "/settings"
    assert "wsp_barrier_enabled" in json.dumps(answered, default=str)


def test_the_flag_is_read_through_effective_settings() -> None:
    """IC-6 on the live objects: the kind's setting is a runtime key and a runtime kind flag, and
    ``kind_enabled`` follows a runtime override with no process restart."""
    from core.config import RUNTIME_KEYS
    from wsp.bundles import RUNTIME_KIND_FLAGS, kind_enabled
    from wsp.models import KIND_SPECS
    from wsp.settings import WSPSettings

    flag = KIND_SPECS["barrier_probe"].setting
    assert flag in RUNTIME_KEYS and flag in RUNTIME_KIND_FLAGS
    runtime_settings.reset()
    assert not kind_enabled("barrier_probe", WSPSettings())
    with barrier_enabled():
        assert kind_enabled("barrier_probe", WSPSettings())
    assert not kind_enabled("barrier_probe", WSPSettings())


# ------------------------------------------------------------------- 12.2: the objective


def test_a_barrier_repair_without_an_objective_is_refused_with_nothing_queued(
    barrier: BarrierServed,
) -> None:
    with barrier_enabled():
        error = barrier.refused(
            barrier.body(barrier_objective=None), "wsp_barrier_objective_required"
        )
    assert error["details"]["allowed"] == ["fewer_false_fires", "more_coverage"]


def test_a_misspelt_objective_is_validation_failed_with_nothing_queued(
    barrier: BarrierServed,
) -> None:
    with barrier_enabled():
        error = barrier.refused(
            barrier.body(barrier_objective="fewer_false_alarms"), "validation_failed"
        )
    assert "fewer_false_alarms" in error["message"]


def test_an_objective_on_a_barrier_inspect_is_validation_failed(barrier: BarrierServed) -> None:
    with barrier_enabled():
        barrier.refused(barrier.body(kind="inspect"), "validation_failed")
        r = barrier.validate(barrier.body(kind="inspect", barrier_objective=None))
    assert r.status_code == 200, r.text
    assert "barrier_objective" not in r.json()["request"]


def test_an_objective_on_an_mlp_run_is_validation_failed_with_nothing_queued(
    served: Served,
) -> None:
    from tests.integration.wsp.mlp_env import mlp_enabled

    body = {**served.body(), "barrier_objective": "fewer_false_fires"}
    with mlp_enabled():
        served.refused(body, "validation_failed", status_for("validation_failed"))
        r = served.client.post("/api/v1/wsp/runs/validate", json=served.body())
    assert r.status_code == 200, r.text
    assert "barrier_objective" not in r.json()["request"]


# -------------------------------------------------------------------- 12.6: no create


def test_create_on_a_barrier_is_refused_at_validate_and_start_with_nothing_queued(
    barrier: BarrierServed,
) -> None:
    with barrier_enabled():
        error = barrier.refused(
            barrier.body(kind="create", barrier_objective=None),
            "wsp_operation_not_supported_for_kind",
        )
    assert "barrier_probe" in error["message"]
