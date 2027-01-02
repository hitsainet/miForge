"""``layer_inputs`` 1 and ``second_moments`` 1 (A2, FR-018.31, WR-55; FTASKS 18.3): the probe's
pooled inputs over the practice TRAIN rows only, on at most 32 named dimensions.

- the figures equal a hand computation to 1e-12;
- the row-source audit: only TRAIN rows are read (``RecordingScorer.touched``), and changing a
  validation row moves nothing while changing a TRAIN row does;
- a bad ``dims`` is refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.unit.wsp_worker.test_class_statistics import _view
from wsp_worker import observation_tools as ot


def _spec(ctx: ot.Context, name: str) -> ot.ToolSpec:
    cost = {"layer_inputs": 1, "second_moments": 2}[name]
    (spec,) = ot.build([{"name": name, "version": "1", "cost": cost}], ctx)
    return spec


def _pooled(raw: dict, dims: list[int]) -> np.ndarray:
    """By hand: each TRAIN row's tokens standardised, averaged, on ``dims``."""
    s = raw["std"]
    scale = np.where(np.abs(s) <= 1e-6, 0.0, 1.0 / np.where(np.abs(s) <= 1e-6, 1.0, s))
    rows = []
    for r in np.flatnonzero(~raw["validation"]):
        lo, hi = raw["offsets"][r], raw["offsets"][r + 1]
        x = (raw["acts"][lo:hi].astype(np.float64) - raw["mean"]) * scale
        rows.append(x.mean(axis=0)[dims])
    return np.stack(rows)


DIMS = [0, 2, 5, 15]


def test_second_moments_equal_the_hand_computation() -> None:
    ctx, _scorer, raw = _view()
    got = ot.second_moments(ctx, dims=DIMS)
    x = _pooled(raw, DIMS)
    assert got["rows"] == x.shape[0] and got["dims"] == DIMS and got["split"] == "train"
    np.testing.assert_allclose(got["second_moment"], x.T @ x / x.shape[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["mean"], x.mean(axis=0), rtol=0, atol=1e-12)


def test_layer_inputs_equal_the_hand_computation() -> None:
    ctx, _scorer, raw = _view()
    got = ot.layer_inputs(ctx, dims=DIMS)
    x = _pooled(raw, DIMS)
    for i, row in enumerate(got["dims"]):
        assert row["dim"] == DIMS[i]
        for key, fn in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
            assert abs(row[key] - float(fn(x[:, i]))) <= 1e-12


@pytest.mark.parametrize("name", ["layer_inputs", "second_moments"])
def test_only_train_rows_are_read(name: str) -> None:
    ctx, scorer, raw = _view()
    getattr(ot, name)(ctx, dims=DIMS)
    train = set(np.flatnonzero(~raw["validation"]).tolist())
    assert scorer.touched and scorer.touched <= train


@pytest.mark.parametrize("name", ["layer_inputs", "second_moments"])
def test_a_validation_row_moves_nothing_and_a_train_row_does(name: str) -> None:
    ctx, _scorer, raw = _view()
    before = getattr(ot, name)(ctx, dims=DIMS)
    acts = raw["acts"].copy()
    v = int(np.flatnonzero(raw["validation"])[0])
    acts[raw["offsets"][v] : raw["offsets"][v + 1]] += 50.0
    after_v = getattr(ot, name)(_view(acts=acts)[0], dims=DIMS)
    assert after_v == before
    t = int(np.flatnonzero(~raw["validation"])[0])
    acts[raw["offsets"][t] : raw["offsets"][t + 1]] += 50.0
    assert getattr(ot, name)(_view(acts=acts)[0], dims=DIMS) != before


@pytest.mark.parametrize("dims", [[], list(range(33)), [0, 0], [16], [-1], "0", [True]])
def test_bad_dims_are_refused(dims: object) -> None:
    ctx, _scorer, _raw = _view()
    with pytest.raises(ot.ObservationToolError):
        ot.second_moments(ctx, dims=dims)


def test_both_are_built_through_the_catalogue_with_their_costs() -> None:
    ctx, _scorer, _raw = _view()
    assert _spec(ctx, "layer_inputs").cost == 1
    assert _spec(ctx, "second_moments").cost == 2
