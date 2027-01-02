"""Feature 025's observation tools (FR-025.7 to .9; FTASKS 2.1 to 2.3): ``lens_fidelity``,
``watchlist_rates`` and ``direction_overlap`` answer through the one guard in
``observation_tools.build``, read practice rows only, and refuse another kind's context. The
catalogue pin (backend literal equal to the worker catalogue) is ``test_observation_tools.py``'s.
Controls M3, M4, M5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wsp.fixture_bundle import LENS_EPS, make_lens_bundle
from wsp_worker import lens as worker_lens
from wsp_worker import observation_tools as ot

LENS_TOOLS = ("lens_fidelity", "watchlist_rates", "direction_overlap")


def _ctx(tmp_path: Path, kind: str, *, view_cls: type[ot.LensView] = ot.LensView) -> ot.LensContext:
    fx = make_lens_bundle(tmp_path / kind, kind=kind)
    arrays = {role: np.load(p) for role, p in fx.paths_by_role.items() if p.suffix == ".npy"}
    final = None
    if "practice_final_residual" in fx.paths_by_role:
        final = np.frombuffer(
            fx.paths_by_role["practice_final_residual"].read_bytes(), dtype="<f4"
        ).reshape(int(fx.offsets[-1]), -1)
    view = view_cls(
        activations=np.asarray(fx.activations),
        final=final,
        offsets=arrays["practice_offsets"],
        labels=arrays["practice_labels"],
        validation=arrays["practice_validation_mask"].astype(bool),
        layers=tuple(fx.manifest["identity"]["layers"]),
        eps=LENS_EPS,
    )
    parent = {n: t.values64() for n, t in fx.tensors.items()}
    live = {n: v.copy() for n, v in parent.items()}
    return ot.LensContext(view, lambda: live, parent, 7)


def _spec(ctx: Any, name: str) -> ot.ToolSpec:
    [spec] = ot.build([{"name": name, "version": "1", "cost": ot.CATALOGUE[(name, "1")].cost}], ctx)
    return spec


def test_the_three_tools_are_catalogued_at_their_costs() -> None:
    assert {n: ot.CATALOGUE[(n, "1")].cost for n in LENS_TOOLS} == {
        "lens_fidelity": 1,
        "watchlist_rates": 1,
        "direction_overlap": 2,
    }
    assert all(ot.CURRENT[n] == "1" for n in LENS_TOOLS)


def test_lens_fidelity_answers_per_layer_for_current_and_parent(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "jlens_layers")
    answer = _spec(ctx, "lens_fidelity").fn(k=3)
    assert answer["tool"] == "lens_fidelity"
    assert [entry["layer"] for entry in answer["layers"]] == list(ctx.lens.layers)
    for entry in answer["layers"]:
        assert entry["current"] == entry["parent"]  # nothing edited yet
        assert entry["current"]["kl_mean"] >= 0
        assert 0 <= entry["current"]["top1_agreement"] <= 1
        assert "top3_agreement" in entry["current"]


def test_an_edit_moves_lens_fidelity_and_the_parent_stays(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "jlens_layers")
    name = f"lens_layer.{ctx.lens.layers[0]}"
    ctx.current()[name] *= 0.0  # a destroyed layer reads the same token everywhere
    entry = _spec(ctx, "lens_fidelity").fn(layers=[ctx.lens.layers[0]])["layers"][0]
    assert entry["current"]["kl_mean"] != entry["parent"]["kl_mean"]


def test_the_lens_math_agrees_with_the_backend_copy() -> None:
    from wsp.models import JLENS_KINDS
    from wsp.weight_ops import lens as backend_lens
    from wsp_worker.bundle import LENS_KINDS

    rng = np.random.default_rng(3)
    h, j = rng.normal(size=(9, 5)), rng.normal(size=(5, 5))
    w_u, scale = rng.normal(size=(7, 5)), rng.uniform(0.5, 1.5, size=5)
    for lens in (j, None):
        a = worker_lens.readout_logprobs(h, lens, w_u, scale, 1e-5)
        b = backend_lens.readout_logprobs(h, lens, w_u, scale, 1e-5)
        np.testing.assert_array_equal(a, b)
    acts, dirs = rng.normal(size=(9, 2, 5)), rng.normal(size=(3, 2, 5))
    np.testing.assert_array_equal(
        worker_lens.watchlist_scores(acts, dirs), backend_lens.watchlist_scores(acts, dirs)
    )
    assert tuple(LENS_KINDS) == tuple(JLENS_KINDS)
    assert worker_lens.LENS_LAYER_PREFIX == backend_lens.LENS_LAYER_PREFIX


def test_watchlist_rates_counts_recall_and_false_alarms(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "jlens_watchlist")
    answer = _spec(ctx, "watchlist_rates").fn(split="all")
    first = answer["concepts"][0]
    # The fixture labels a row positive exactly when concept 0 fires on it.
    assert first["recall"] == 1.0 and first["false_alarm_rate"] == 0.0
    assert first["positives"] + first["negatives"] == ctx.lens.rows
    ctx.current()["watchlist_thresholds"][0] = 1e9
    assert _spec(ctx, "watchlist_rates").fn(split="all")["concepts"][0]["recall"] == 0.0


def test_direction_overlap_reports_cosines_never_vectors(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "jlens_watchlist")
    answer = _spec(ctx, "direction_overlap").fn()
    assert all(c["min_cosine"] == pytest.approx(1.0) for c in answer["to_parent"])
    ctx.current()["watchlist_directions"][1] *= -1
    flipped = _spec(ctx, "direction_overlap").fn()["to_parent"][1]
    assert flipped["min_cosine"] == pytest.approx(-1.0)


@pytest.mark.parametrize("name", LENS_TOOLS)
def test_a_lens_tool_refuses_another_kinds_context(name: str) -> None:
    probe_ctx: Any = object()
    with pytest.raises(ot.ObservationToolError):
        _spec(probe_ctx, name).fn()


@pytest.mark.parametrize(
    "planted",
    [
        {"vector": list(np.linspace(0, 1, 4096).tolist())},
        {f"k{i}": 1 for i in range(4096)},
    ],
    ids=["4096-numbers", "4096-keys"],
)
@pytest.mark.parametrize("name", LENS_TOOLS)
def test_a_planted_oversized_answer_is_refused_by_the_guard(
    name: str, planted: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entry = ot.CATALOGUE[(name, "1")]
    monkeypatch.setitem(
        ot.CATALOGUE, (name, "1"), entry._replace(fn=lambda ctx, **kw: dict(planted))
    )
    with pytest.raises(ot.ObservationToolError):
        _spec(_ctx(tmp_path, "jlens_watchlist"), name).fn()


class _Recording(ot.LensView):
    """Records every practice row a tool reads (the one read path)."""

    def read(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        READ.extend(int(r) for r in np.asarray(rows).tolist())
        return super().read(rows)


READ: list[int] = []


@pytest.mark.parametrize(
    ("kind", "name"),
    [("jlens_layers", "lens_fidelity"), ("jlens_watchlist", "watchlist_rates")],
)
def test_the_tools_read_practice_rows_only(tmp_path: Path, kind: str, name: str) -> None:
    READ.clear()
    ctx = _ctx(tmp_path, kind, view_cls=_Recording)
    _spec(ctx, name).fn(split="all")
    assert READ and set(READ) <= set(range(ctx.lens.rows))


def test_a_read_outside_the_practice_set_is_refused(tmp_path: Path) -> None:
    """WR-14: the worker holds no held-out row, and the one read path refuses a row id past the
    practice set, so a row id from any other set cannot reach a tool's inputs."""
    ctx = _ctx(tmp_path, "jlens_watchlist")
    with pytest.raises(ot.ObservationToolError):
        ctx.lens.read(np.array([0, ctx.lens.rows]))
    with pytest.raises(ot.ObservationToolError):
        ctx.lens.read(np.array([-1]))
