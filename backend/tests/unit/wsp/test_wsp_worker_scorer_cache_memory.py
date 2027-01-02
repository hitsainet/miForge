"""034-B debt (D48): the worker's memory estimate counts its scorer caches.

``wsp_worker.scoring.Scorer`` keeps a composed per-token cache (up to ``CACHE_ENTRIES`` heads
within ``CACHE_MAX_BYTES``) and, for a barrier head, a per-sub-barrier ``b_k`` cache (as many
heads' worth of sub-barriers, within its own ``CACHE_MAX_BYTES``). ``capacity.memory_estimate``
left both out, so a barrier bundle whose caches did not fit the worker passed freeze and would
have been OOM-killed after its approval.

The backend restates the worker's figures (it imports nothing from the worker's scorer), so:

- each restated constant equals the worker's own (the live module, not its source);
- the estimate bounds the caches' MEASURED peak on a real worker scorer driven through many heads,
  and equals it once every bound is reached (a recording dict replaces each cache, so the figure
  comes from the worker's own allocations, not the formula under test), with the byte bound both
  far away and binding;
- ``memory_estimate`` carries the part for every scored kind (and for the supplements), none for a
  J-Lens kind, and a barrier bundle that fits only without its caches is refused.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wsp import capacity
from wsp.fixture_bundle import make_barrier_bundle, make_mlp_bundle
from wsp.settings import WSPSettings
from wsp_worker import kinds, scoring
from wsp_worker.scoring import Scorer

GIB = 1024**3


def test_the_restated_figures_are_the_workers() -> None:
    assert capacity.SCORER_CACHE_ENTRIES == scoring.CACHE_ENTRIES
    assert capacity.SCORER_CACHE_MAX_BYTES == scoring.CACHE_MAX_BYTES
    scored = {
        bundle
        for bundle, function in kinds.BUNDLE_FUNCTIONS.items()
        if kinds.FUNCTION_KINDS[function] in kinds.SCORER_FAMILIES
    }
    assert set(capacity.SCORED_KINDS) == scored


class Peak(OrderedDict[str, Any]):
    """A cache that records its bytes after every insertion (the scorer evicts only after it has
    inserted, so the largest of these is the cache's peak)."""

    def __init__(self) -> None:
        super().__init__()
        self.peak = 0

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, value)
        self.peak = max(self.peak, sum(int(e.nbytes) for e in self.values()))


def _drive(scorer: Scorer, head: dict[str, np.ndarray], heads: int) -> tuple[Peak, Peak]:
    """Score every row of ``heads`` distinct heads (each with ``mean`` moved, so every
    sub-barrier's key changes too), then one more that moves a single sub-barrier when there is
    one; answer the two recording caches."""
    composed, subs = Peak(), Peak()
    scorer._cache, scorer._subs = composed, subs  # type: ignore[assignment]
    rows = np.arange(scorer.rows)
    for i in range(heads):
        mean = head["mean"].copy()
        mean[0] += 0.125 * (i + 1)
        scorer.score({**head, "mean": mean}, rows)
    one = sorted(n for n in head if n.startswith("barrier.0.") and n.endswith(".bias"))
    if one:
        bias = head[one[0]].copy()
        bias[0] += 1.0
        scorer.score({**head, one[0]: bias}, rows)
    return composed, subs


def _fixture(tmp_path: Path, kind: str) -> tuple[Any, dict[str, np.ndarray], int]:
    if kind == "barrier_probe":
        fx = make_barrier_bundle(tmp_path / "b", k=3, rows=30)
    else:
        fx = make_mlp_bundle(tmp_path / "m", widths=(6, 4), rows=30)
    head = {n: t.values64() for n, t in fx.tensors.items()}
    return fx, head, kinds.barrier_count(fx.manifest["function"])


@pytest.mark.parametrize("kind", ["barrier_probe", "mlp_probe"])
@pytest.mark.parametrize("bound", ["far", "binding"])
def test_the_estimate_is_the_worker_scorers_measured_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, bound: str
) -> None:
    fx, head, k = _fixture(tmp_path, kind)
    tokens, rows = int(fx.manifest["practice"]["tokens"]), int(fx.manifest["practice"]["rows"])
    query = "attention_query" in head
    if bound == "binding":
        # Two and a half composed entries: the byte bound, not the entry count, evicts.
        entry = 4 * (tokens + 1) * (1 + int(query) + k) + rows
        monkeypatch.setattr(scoring, "CACHE_MAX_BYTES", int(2.5 * entry))
        monkeypatch.setattr(capacity, "SCORER_CACHE_MAX_BYTES", int(2.5 * entry))
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets, workers=1)
    composed, subs = _drive(scorer, head, heads=3 * scoring.CACHE_ENTRIES)
    measured = composed.peak + subs.peak
    assert measured > 0 and (subs.peak > 0) == (k > 0)
    assert capacity.scorer_cache_bytes(tokens, rows, barriers=k, query=query) == measured


def test_memory_estimate_counts_every_practice_scorers_caches(tmp_path: Path) -> None:
    fx, _head, k = _fixture(tmp_path, "barrier_probe")
    practice = fx.manifest["practice"]
    one = capacity.scorer_cache_bytes(int(practice["tokens"]), int(practice["rows"]), barriers=k)
    est = capacity.memory_estimate(fx.manifest)
    assert est["scorer_cache"] == capacity.PRACTICE_SCORERS * one > 0
    assert est["total"] == sum(v for name, v in est.items() if name != "total")


def test_the_supplements_scorers_are_counted_and_a_lens_kind_has_none() -> None:
    manifest: dict[str, Any] = {
        "bundle_kind": "linear_probe",
        "tensors": [{"name": "weight", "shape": [64], "dtype": "float32", "editable": True}],
        "practice": {
            "dtype": "float16",
            "tokens": 1000,
            "rows": 10,
            "supplements": [{"tokens": 300, "rows": 4}, {"tokens": 200, "rows": 6}],
        },
    }
    est = capacity.memory_estimate(manifest)
    assert est["scorer_cache"] == (
        capacity.PRACTICE_SCORERS * capacity.scorer_cache_bytes(1000, 10)
        + capacity.SUPPLEMENT_SCORERS * capacity.scorer_cache_bytes(500, 10)
    )
    assert (
        capacity.memory_estimate({**manifest, "bundle_kind": "jlens_layers"})["scorer_cache"] == 0
    )


def production_barrier() -> dict[str, Any]:
    """A barrier head of K = 8 over the phase-2 practice set's shape (4,257,928 tokens in 33,550
    rows, run ``wsp_cb092cedad97``), each sub-barrier widths [256] at d = 4096."""
    tensors: list[dict[str, Any]] = [
        {"name": "mean", "shape": [4096], "dtype": "float32", "editable": False},
        {"name": "std", "shape": [4096], "dtype": "float32", "editable": False},
    ]
    for kk in range(8):
        for i, shape in enumerate(([256, 4096], [1, 256])):
            tensors.append(
                {"name": f"barrier.{kk}.layers.{i}.weight", "shape": shape, "dtype": "float32"}
                | {"editable": True}
            )
    return {
        "bundle_kind": "barrier_probe",
        "function": {
            "kind": "barrier_probe/v1",
            "barrier": {"barriers": [str(n) for n in range(8)]},
        },
        "tensors": tensors,
        "practice": {"dtype": "float16", "tokens": 4_257_928, "rows": 33_550, "d_model": 4096},
    }


def test_a_barrier_bundle_that_fits_only_without_its_caches_is_refused() -> None:
    """The defect: the same bundle passed freeze with the caches left out."""
    manifest = production_barrier()
    est = capacity.memory_estimate(manifest)
    caches = est["scorer_cache"]
    # Measured on the worker's figures: the composed entry (9 float32 per token) keeps 3 heads,
    # the b_k cache 15 sub-barriers; four scorers' worth is several GiB.
    assert caches > 4 * GIB
    without = est["total"] - caches
    tight = WSPSettings(wsp_worker_memory_bytes=without + 64 * 1024 * 1024)
    found = capacity.memory_refusal(manifest, tight)
    assert found is not None and found[0] == "wsp_bundle_too_large_for_worker_memory"
    assert "scorer_cache" in found[1]
    assert (
        capacity.memory_refusal(manifest, WSPSettings(wsp_worker_memory_bytes=est["total"])) is None
    )
