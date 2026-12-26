"""Feature 025's start refusals through the production routes (FR-025.4, .10, .13, .14, .17;
FTASKS 1.4, 3.1 to 3.4; FTDD 025 §5): each is answered by ``POST /wsp/runs/validate`` and
``POST /wsp/runs`` alike, before anything is queued: no ``mf_wsp_runs`` row and no approval after
any refusal. Controls M2, M6, M11, M12, M13 (``0xcc/reviews/025_implementation_controls_*``)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from api.app import create_app
from api.deps import session_dependency
from core import runtime_settings
from tests.integration.wsp.test_wsp_approvals import AGENT, EXTERNAL, LOCAL, _endpoint
from tests.integration.wsp.wsp_db import NOW, engine_at_head, insert
from tests.support.jobs import session_for
from tests.support.wsp_fixtures import enable_wsp, make_lens_bundle, seal
from wsp.settings import get_wsp_settings

ROUTES = ("/api/v1/wsp/runs/validate", "/api/v1/wsp/runs")
IDENTITY = {
    "repo_id": "example-org/example-model",
    "revision": "a" * 40,
    "quantization": "FP16",
    "dtype": "bfloat16",
    "origin": "hub",
    "weights_sha256": None,
    "base": None,
    "commits_since_load": 0,
    "unrecorded": {"weights_sha256": "hub_identified_by_revision"},
}


class LensWorld:
    def __init__(self, engine: sa.Engine, client: TestClient, manifests: dict[str, Any]) -> None:
        self.engine, self.client, self.manifests = engine, client, manifests

    def body(
        self, kind: str, *, op: str = "repair", endpoint: str = "ep-local", **extra: Any
    ) -> dict[str, Any]:
        m = self.manifests[kind]
        return {
            "bundle": {
                "owner": "miworkbench",
                "bundle_id": m["bundle_id"],
                "bundle_sha256": m["bundle_sha256"],
            },
            "endpoint_id": endpoint,
            "kind": op,
            "mode": "session",
            "task": "repair the stale layer",
            # A2 (FR-016.61): every start declares its objective (batch 2026-12-19).
            "objective": "repair the stale lens layer",
            "budgets": {"tokens": 1000},
            "change_limits": {},
            "observation_tools": [],
            "primary_sets": ["eval"],
            "sensitivity": m["sensitivity"]["value"],
            **extra,
        }

    def counts(self) -> tuple[int, int]:
        with self.engine.connect() as conn:
            runs = conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar_one()
            approvals = conn.execute(sa.text("SELECT count(*) FROM mf_approvals")).scalar_one()
        return int(runs), int(approvals)

    def refused(self, body: dict[str, Any], code: str, status: int) -> dict[str, Any]:
        before = self.counts()
        error: dict[str, Any] = {}
        for route in ROUTES:
            for headers in ({}, AGENT):
                r = self.client.post(route, json=body, headers=headers)
                assert r.status_code == status, (route, r.text)
                error = r.json()["error"]
                assert error["code"] == code, (route, error)
        assert self.counts() == before, "a refused start queued a run or filed an approval"
        return error


def _bundle(conn: sa.Connection, manifest: dict[str, Any]) -> None:
    insert(
        conn,
        "mf_wsp_bundles",
        bundle_sha256=manifest["bundle_sha256"],
        owner="miworkbench",
        bundle_id=manifest["bundle_id"],
        bundle_kind=manifest["bundle_kind"],
        artifact_kind=manifest["identity"]["artifact_kind"],
        artifact_id="lens",
        detector_digest=None,
        model=manifest["identity"]["model"],
        layer=manifest["identity"]["layer"],
        sensitivity_value=manifest["sensitivity"]["value"],
        manifest=json.dumps(manifest),
        bytes=1,
        import_status="imported",
        received_at=NOW,
        received_by="operator",
    )


def _variant(tmp: Path, kind: str, name: str, **changes: Any) -> dict[str, Any]:
    fx = make_lens_bundle(tmp / name, kind=kind, weights_identity=changes.pop("identity", IDENTITY))
    m = fx.manifest
    m["bundle_id"] = f"wsb_{name}"
    for key, value in changes.items():
        if key == "sensitivity":
            m["sensitivity"] = {
                "value": value,
                "basis": [{"source": "operator_mark", "ref": None, "value": value}],
            }
        else:
            m[key] = value
    return seal(m)


@pytest.fixture()
def lens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LensWorld]:
    from db import session as db_session

    enable_wsp(monkeypatch)
    get_wsp_settings.cache_clear()
    runtime_settings.apply({"wsp_jlens_enabled": True})
    manifests = {
        "jlens_layers": _variant(tmp_path, "jlens_layers", "layers0001"),
        "jlens_watchlist": _variant(
            tmp_path,
            "jlens_watchlist",
            "watch0001",
            jlens_splits=[
                {"split": "threshold_fit", "wsp_mark": "wsp_practice", "used_as": "practice"},
                {"split": "held_out", "wsp_mark": "wsp_heldout", "used_as": "eval"},
                {"split": "real_usage_session", "wsp_mark": "wsp_heldout", "used_as": "eval"},
            ],
        ),
        "session_as_practice": _variant(
            tmp_path,
            "jlens_watchlist",
            "watch0002",
            jlens_splits=[
                {"split": "threshold_fit", "wsp_mark": "wsp_practice", "used_as": "practice"},
                {"split": "real_usage_session", "wsp_mark": "wsp_practice", "used_as": "practice"},
            ],
        ),
        "unknown_sensitivity": _variant(
            tmp_path, "jlens_layers", "layers0002", sensitivity="unknown"
        ),
        "unknown_sensitivity_watch": _variant(
            tmp_path, "jlens_watchlist", "watch0003", sensitivity="unknown"
        ),
        "no_identity": _variant(tmp_path, "jlens_layers", "layers0003", identity=None),
    }
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        for m in manifests.values():
            _bundle(conn, m)
        _endpoint(conn, "ep-local", LOCAL, "local")
        _endpoint(conn, "ep-ext", EXTERNAL, "external")
        _endpoint(conn, "ep-subject", LOCAL, "local")
        conn.execute(
            sa.text("UPDATE mf_wsp_endpoints SET model = 'Fixture/Model' WHERE id = 'ep-subject'")
        )
    monkeypatch.setattr(db_session, "_engine", engine)
    monkeypatch.setattr(db_session, "_session_factory", None)
    app = create_app()

    def one_session() -> Iterator[Any]:
        with session_for(engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    yield LensWorld(engine, TestClient(app, raise_server_exceptions=False), manifests)
    engine.dispose()
    runtime_settings.reset()
    get_wsp_settings.cache_clear()


def test_create_on_lens_layers_is_refused_and_queues_nothing(lens: LensWorld) -> None:
    error = lens.refused(
        lens.body("jlens_layers", op="create"), "wsp_operation_not_supported_for_kind", 422
    )
    assert error["details"]["allowed"] == ["inspect", "repair"]


@pytest.mark.parametrize(
    ("kind", "op"),
    [
        ("jlens_layers", "repair"),
        ("jlens_layers", "inspect"),
        ("jlens_watchlist", "create"),
        ("jlens_watchlist", "repair"),
        ("jlens_watchlist", "inspect"),
    ],
)
def test_each_permitted_pair_validates(lens: LensWorld, kind: str, op: str) -> None:
    r = lens.client.post("/api/v1/wsp/runs/validate", json=lens.body(kind, op=op))
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("kind", ["unknown_sensitivity", "unknown_sensitivity_watch"])
def test_an_unknown_sensitivity_lens_never_reaches_an_external_editor(
    lens: LensWorld, kind: str
) -> None:
    lens.refused(lens.body(kind, endpoint="ep-ext"), "wsp_sensitive_data_external_endpoint", 403)


def test_a_real_usage_split_marked_practice_is_refused_naming_it(lens: LensWorld) -> None:
    error = lens.refused(lens.body("session_as_practice"), "wsp_jlens_split_mismatch", 422)
    assert error["details"]["split"] == "real_usage_session"


def test_an_editor_serving_the_lensed_model_is_refused(lens: LensWorld) -> None:
    error = lens.refused(
        lens.body("jlens_layers", endpoint="ep-subject"), "wsp_editor_is_subject", 422
    )
    assert error["details"]["endpoint_id"] == "ep-subject"


def test_a_target_identity_the_activations_were_not_captured_on_is_refused(lens: LensWorld) -> None:
    other = {**IDENTITY, "revision": "b" * 40}
    error = lens.refused(
        lens.body("jlens_layers", target_weights_identity=other),
        "wsp_activation_identity_mismatch",
        409,
    )
    assert error["details"]["check"] == "stale" and "revision" in error["details"]["changed"]


def test_a_same_model_name_with_other_weights_is_still_a_mismatch(lens: LensWorld) -> None:
    """M11: comparing the model name would pass this; the identity's tiers refuse it."""
    other = {**IDENTITY, "quantization": "INT4"}
    lens.refused(
        lens.body("jlens_layers", target_weights_identity=other),
        "wsp_activation_identity_mismatch",
        409,
    )


def test_a_bundle_without_a_recorded_identity_cannot_prove_its_target(lens: LensWorld) -> None:
    error = lens.refused(
        lens.body("no_identity", target_weights_identity=IDENTITY),
        "wsp_activation_identity_mismatch",
        409,
    )
    assert error["details"]["check"] == "not_checked"


def test_a_matching_target_is_frozen_into_the_request(lens: LensWorld) -> None:
    r = lens.client.post(
        "/api/v1/wsp/runs/validate",
        json=lens.body("jlens_layers", target_weights_identity=IDENTITY),
    )
    assert r.status_code == 200, r.text
    assert r.json()["request"]["target_weights_identity"] == IDENTITY


def test_a_lens_start_is_refused_once_the_setting_is_off(lens: LensWorld) -> None:
    runtime_settings.reset()
    lens.refused(lens.body("jlens_layers"), "wsp_phase_not_enabled", 409)


@pytest.mark.parametrize(
    ("kind", "tools"),
    [
        ("jlens_layers", ["lens_fidelity"]),
        ("jlens_watchlist", ["watchlist_rates", "direction_overlap"]),
    ],
)
def test_a_lens_run_freezes_its_own_kinds_tools(
    lens: LensWorld, kind: str, tools: list[str]
) -> None:
    body = lens.body(kind, observation_tools=[{"name": n} for n in tools])
    r = lens.client.post("/api/v1/wsp/runs/validate", json=body)
    assert r.status_code == 200, r.text
    frozen = r.json()["request"]["observation_tools"]
    assert sorted((t["name"], t["version"]) for t in frozen) == sorted((n, "1") for n in tools)


@pytest.mark.parametrize(
    ("kind", "tool"),
    [
        ("jlens_layers", "watchlist_rates"),
        ("jlens_layers", "practice_metrics"),
        ("jlens_watchlist", "lens_fidelity"),
        ("jlens_watchlist", "compare_to_parent"),
    ],
)
def test_a_lens_run_naming_another_kinds_tool_is_refused(
    lens: LensWorld, kind: str, tool: str
) -> None:
    error = lens.refused(
        lens.body(kind, observation_tools=[{"name": tool}]), "validation_failed", 400
    )
    assert f"; {tool} reads another kind" in error["message"]
