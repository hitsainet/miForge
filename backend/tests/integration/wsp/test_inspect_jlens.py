"""Feature 025 (FR-025.5; FTASKS 2.4): ``POST /wsp/weight-ops/inspect`` on an imported J-Lens
bundle answers the lens block (distance from the identity, relative distance and condition number
per layer) or the watchlist block (per-layer cosine summary, thresholds), recomputed here from the
stored tensors, and never the vectors themselves.

Through the route, the answer check (``tests/support/answer_validator.py``) refuses the two blocks
until ``miforge-answers-v1.json`` is regenerated, which waits on the operator's decision Q-025-A
(``0xcc/reviews/025_entry_2026-12-18.md``); the route test lands with that regeneration."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core import runtime_settings
from tests.integration.wsp.test_bundle_import_jlens import Env
from wsp.settings import get_wsp_settings


@pytest.fixture(params=["jlens_layers", "jlens_watchlist"])
def api(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Env, TestClient]]:
    from api.app import create_app
    from api.deps import session_dependency
    from tests.support.jobs import session_for

    runtime_settings.apply({"wsp_jlens_enabled": True})
    env = Env(tmp_path, request.param)
    assert env.run()[0] == "imported"
    monkeypatch.setenv("WSP_BUNDLE_ROOT", str(env.settings.wsp_bundle_root))
    get_wsp_settings.cache_clear()
    app = create_app()

    def one_session() -> Iterator[Any]:
        with session_for(env.engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    yield env, TestClient(app, raise_server_exceptions=False)
    get_wsp_settings.cache_clear()
    runtime_settings.reset()
    env.engine.dispose()


def test_the_stored_bundles_figures(api: tuple[Env, TestClient]) -> None:
    """The figures over the imported bundle's stored heads, without the route's answer check."""
    from api.v1.endpoints.wsp_ops import bundle_tensors
    from tests.support.jobs import session_for
    from wsp.weight_ops import inspect as inspect_ops

    env, _ = api
    with session_for(env.engine) as session:
        row, stored = bundle_tensors(session, env.manifest["bundle_sha256"])
    _assert_figures(env, inspect_ops.inspect_tensors(stored, bundle_kind=row.bundle_kind))


def _assert_figures(env: Env, report: dict[str, Any]) -> None:
    tensors = {n: t.values64() for n, t in env.bundle.tensors.items()}
    if env.manifest["bundle_kind"] == "jlens_layers":
        assert "watchlist" not in report
        layers = report["lens"]["layers"]
        assert [x["name"] for x in layers] == ["lens_layer.2", "lens_layer.5"]
        for entry in layers:
            j = tensors[entry["name"]]
            eye = np.eye(j.shape[0])
            s = np.linalg.svd(j, compute_uv=False)
            assert entry["distance_from_identity"] == pytest.approx(np.linalg.norm(j - eye))
            assert entry["relative_distance"] == pytest.approx(
                np.linalg.norm(j - eye) / np.linalg.norm(eye)
            )
            assert entry["condition_number"] == pytest.approx(s[0] / s[-1])
    else:
        block = report["watchlist"]
        d = tensors["watchlist_directions"]
        assert block["concepts"] == d.shape[0]
        assert len(block["per_layer"]) == d.shape[1]
        for layer, entry in enumerate(block["per_layer"]):
            v = d[:, layer, :] / np.linalg.norm(d[:, layer, :], axis=1, keepdims=True)
            cos = v @ v.T
            iu = np.triu_indices(d.shape[0], k=1)
            assert entry["max_abs_cosine"] == pytest.approx(np.max(np.abs(cos[iu])))
            assert {(p["a"], p["b"]) for p in entry["top_pairs"]} == set(zip(*iu, strict=True))
        assert block["thresholds"]["mean"] == pytest.approx(
            float(np.mean(tensors["watchlist_thresholds"]))
        )
