"""``class_statistics`` v1 (E7, operator decisions 2026-11-28 and E7-PREVISION 2026-12-12; 018 FTDD
addendum §2.1): per-class summaries of the practice TRAIN rows, capped, through the observation
tools' answer guard.

- it reads the TRAIN rows only for its statistics: a validation row's activations, however
  changed, move no statistic (the control: changing a TRAIN row does);
- its figures are the closed form computed here by hand;
- an answer at its largest (``top_k`` 50 on a 4,096-wide probe) passes the bounded guard and
  carries 50 dimensions, never the vector; 51 is refused;
- it refuses below ``MIN_CLASS_ROWS`` rows in a class.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from wsp_worker import observation_tools as ot
from wsp_worker.scoring import Scorer, auroc

FUNCTION = {"kind": "linear_probe/v1", "linear_probe": {"rule": "mean", "params": {}}}


class RecordingScorer(Scorer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.touched: set[int] = set()

    def read_rows(self, first: int, stop: int) -> np.ndarray:
        self.touched.update(range(int(first), int(stop)))
        return super().read_rows(first, stop)


def _view(
    rows: int = 60, d: int = 16, seed: int = 0, acts: np.ndarray | None = None
) -> tuple[ot.Context, RecordingScorer, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    lengths = np.full(rows, 3)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    labels = (np.arange(rows) % 2).astype(np.int64)
    drawn = rng.standard_normal((int(offsets[-1]), d)).astype(np.float32)
    drawn[np.repeat(labels.astype(bool), lengths), :3] += 2.0  # the signal sits in dims 0-2
    acts = drawn if acts is None else acts
    validation = np.zeros(rows, dtype=bool)
    validation[::5] = True
    scorer = RecordingScorer(FUNCTION, acts, offsets, workers=1)
    view = ot.PracticeView(scorer, labels, validation, np.zeros(rows, dtype=bool), target_fpr=0.1)
    parent = {
        "weight": np.zeros(d),
        "bias": np.zeros(1),
        "mean": rng.standard_normal(d) * 0.1,
        "std": np.abs(rng.standard_normal(d)) + 0.5,
    }
    parent["std"][d - 1] = 0.0  # a degenerate channel
    raw = {"acts": acts, "offsets": offsets, "labels": labels, "validation": validation}
    return ot.Context(view, lambda: dict(parent), parent, seed=3), scorer, {**raw, **parent}


@pytest.fixture(autouse=True)
def _few_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ot, "MIN_CLASS_ROWS", 5)


def _tool(ctx: ot.Context) -> ot.ToolSpec:
    (spec,) = ot.build([{"name": "class_statistics", "version": "1", "cost": 4}], ctx)
    return spec


def test_the_figures_are_the_closed_form_on_train_rows() -> None:
    ctx, _, raw = _view()
    answer = _tool(ctx).fn(top_k=5)
    train = np.flatnonzero(~raw["validation"])
    means = np.stack(
        [
            raw["acts"][raw["offsets"][r] : raw["offsets"][r + 1]].astype(np.float64).mean(0)
            for r in train
        ]
    )
    scale = np.where(
        np.abs(raw["std"]) <= 1e-6, 0.0, 1.0 / np.where(raw["std"] == 0, 1.0, raw["std"])
    )
    z = (means - raw["mean"]) * scale
    y = raw["labels"][train].astype(bool)
    diff = z[y].mean(0) - z[~y].mean(0)
    pooled = np.sqrt(((y.sum() - 1) * z[y].var(0) + ((~y).sum() - 1) * z[~y].var(0)) / (len(y) - 2))
    smd = np.where(pooled > 0, diff / np.where(pooled > 0, pooled, 1), 0)
    top = np.argsort(-np.abs(smd), kind="stable")[:5]
    assert [d["dim"] for d in answer["top_dimensions"]] == top.tolist()
    assert set(top[:3].tolist()) == {0, 1, 2}
    for item, j in zip(answer["top_dimensions"], top, strict=True):
        assert item["smd"] == pytest.approx(smd[j], rel=1e-9)
        assert item["mean_positive"] == pytest.approx(z[y].mean(0)[j], rel=1e-9)
        assert item["mean_negative"] == pytest.approx(z[~y].mean(0)[j], rel=1e-9, abs=1e-12)
    assert answer["rows"] == {"positive": int(y.sum()), "negative": int((~y).sum())}
    assert answer["diff_of_means"]["norm"] == pytest.approx(np.linalg.norm(diff), rel=1e-9)
    assert answer["diff_of_means"]["cos_current_weight"] is None  # the weight is zero
    v = np.flatnonzero(raw["validation"])
    scorer = Scorer(FUNCTION, raw["acts"], raw["offsets"], workers=1)
    head = {"weight": diff, "bias": np.zeros(1), "mean": raw["mean"], "std": raw["std"]}
    assert answer["diff_of_means"]["validation_auroc"] == auroc(
        scorer.score(head, v), raw["labels"][v]
    )
    assert answer["pooling"] == ot.POOLING and answer["split"] == "train"


def test_the_statistics_read_train_rows_only() -> None:
    """A validation row's activations, however changed, move no statistic; the control: one
    changed TRAIN row does. (The worker holds no held-out row at all: miWorkbench captures them,
    D7, WR-14.)"""
    ctx, scorer, raw = _view()
    first = _tool(ctx).fn(top_k=8)
    stats_rows = set(scorer.touched)
    validation = np.flatnonzero(raw["validation"])
    train = np.flatnonzero(~raw["validation"])
    # The statistics' reads: train rows, plus the validation rows the AUROC figure scores.
    assert stats_rows <= set(train.tolist()) | set(validation.tolist())

    def stats(answer: dict[str, Any]) -> Any:
        return answer["rows"], answer["top_dimensions"], answer["diff_of_means"]["norm"]

    moved = raw["acts"].copy()
    for r in validation:
        moved[raw["offsets"][r] : raw["offsets"][r + 1]] += 50.0
    ctx2, _, _ = _view(acts=moved)
    assert stats(_tool(ctx2).fn(top_k=8)) == stats(first)

    control = raw["acts"].copy()
    r = int(train[0])
    control[raw["offsets"][r] : raw["offsets"][r + 1]] += 50.0
    ctx3, _, _ = _view(acts=control)
    assert stats(_tool(ctx3).fn(top_k=8)) != stats(first)


def test_the_largest_answer_passes_the_guard_and_never_carries_the_vector() -> None:
    ctx, _, _raw = _view(rows=40, d=4096)
    answer = _tool(ctx).fn(top_k=ot.MAX_TOP_DIMENSIONS)
    json.dumps(answer)
    assert len(answer["top_dimensions"]) == ot.MAX_TOP_DIMENSIONS
    assert ot.numbers_and_names_only(answer) is answer
    with pytest.raises(ot.ObservationToolError):
        _tool(ctx).fn(top_k=ot.MAX_TOP_DIMENSIONS + 1)
    for bad in (0, True, "5", 2.0):
        with pytest.raises(ot.ObservationToolError):
            _tool(ctx).fn(top_k=bad)


def test_it_refuses_below_the_minimum_rows_per_class(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _, _ = _view(rows=20)
    monkeypatch.setattr(ot, "MIN_CLASS_ROWS", 20)
    with pytest.raises(ot.ObservationToolError) as caught:
        _tool(ctx).fn()
    assert caught.value.code == "worker_observation_tool_too_few_rows"


def test_it_is_in_the_catalogue_and_the_backends_freeze_list() -> None:
    from wsp.freeze import CURRENT_OBSERVATION_TOOLS, OBSERVATION_TOOLS

    assert ot.CATALOGUE[("class_statistics", "1")].cost == 4
    assert OBSERVATION_TOOLS[("class_statistics", "1")] == 4
    assert CURRENT_OBSERVATION_TOOLS["class_statistics"] == "1"
