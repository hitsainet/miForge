"""Feature 025 (FR-025.7): a J-Lens bundle's session gets the lens tools' context, and the lens
tools run through ``build`` on it; a probe bundle keeps the probe context."""

from __future__ import annotations

from pathlib import Path

import pytest

from wsp.fixture_bundle import make_lens_bundle
from wsp_worker import bundle as bundle_mod
from wsp_worker import observation_tools
from wsp_worker.miwsp_engine import session
from wsp_worker.miwsp_engine.store import TensorStore

NO_LIMITS = {"max_changed_entries": None, "allowed_tensors": None, "frozen_tensors": []}


@pytest.mark.parametrize("kind", ["jlens_layers", "jlens_watchlist"])
def test_lens_bundle_gets_a_lens_context(tmp_path: Path, kind: str) -> None:
    fx = make_lens_bundle(tmp_path / kind, kind=kind)
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    bundle = bundle_mod.load(fx.root, fx.manifest, files)
    store = TensorStore(bundle, NO_LIMITS, zero_start=False)
    ctx = session.observation_context(bundle, store)
    assert isinstance(ctx, observation_tools.LensContext)
    assert ctx.lens.layers == (2, 5)
    assert ctx.lens.rows == 16
    if kind == "jlens_layers":
        assert ctx.lens.final is not None
        out = observation_tools.lens_fidelity(ctx, layers=[2], k=1, split="all")
        assert out["layers"]
    else:
        assert ctx.lens.final is None
        out = observation_tools.watchlist_rates(ctx, concepts=[0], split="all")
        assert out
