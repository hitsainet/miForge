"""Feature 025 (FTASKS 4.4): the worker's J-Lens row scorer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wsp.fixture_bundle import make_lens_bundle
from wsp_worker import bundle as bundle_mod
from wsp_worker import lens as lens_math
from wsp_worker.lens_scoring import LensScorer, bundle_scorer
from wsp_worker.scoring import Scorer, ScoringError


def _load(tmp: Path, kind: str) -> bundle_mod.Bundle:
    fx = make_lens_bundle(tmp / kind, kind=kind)
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    return bundle_mod.load(fx.root, fx.manifest, files)


def _fixed(b: bundle_mod.Bundle) -> dict[str, np.ndarray]:
    return {n: t.values().astype(np.float64) for n, t in b.tensors.items()}


def test_a_watchlist_row_fires_exactly_when_a_token_clears_a_threshold(tmp_path: Path) -> None:
    b = _load(tmp_path, "jlens_watchlist")
    scorer = bundle_scorer(b)
    assert isinstance(scorer, LensScorer)
    t = _fixed(b)
    scores = scorer.score(t, np.arange(scorer.rows))
    for row in range(scorer.rows):
        h = scorer.tokens(row)
        s = lens_math.watchlist_scores(h, t["watchlist_directions"])
        fired = bool((s >= t["watchlist_thresholds"][None, :]).any())
        assert (scores[row] >= 0) == fired
    # Labels follow concept 0 firing, so the score ranks them perfectly on concept 0's share.
    assert scores.dtype == np.float32


def test_a_layers_row_is_minus_its_mean_kl(tmp_path: Path) -> None:
    b = _load(tmp_path, "jlens_layers")
    scorer = bundle_scorer(b)
    t = _fixed(b)
    got = scorer.score(t, [0])[0]
    start, end = int(scorer.offsets[0]), int(scorer.offsets[1])
    h = np.asarray(b.practice.activations[start:end], dtype=np.float64)
    final = np.asarray(b.practice.final[start:end], dtype=np.float64)  # type: ignore[index]
    model = lens_math.readout_logprobs(final, None, t["unembedding"], t["final_norm"], 1e-5)
    kls = [
        lens_math.kl_rows(
            model,
            lens_math.readout_logprobs(
                h[:, i, :], t[f"lens_layer.{n}"], t["unembedding"], t["final_norm"], 1e-5
            ),
        ).mean()
        for i, n in enumerate((2, 5))
    ]
    assert got == pytest.approx(-np.mean(kls), rel=1e-5)
    edited = dict(t)
    edited["lens_layer.2"] = np.eye(6)
    assert scorer.score(edited, [0])[0] != got


def test_a_probe_function_keeps_the_probe_scorer() -> None:
    fn = {"kind": "linear_probe/v1", "linear_probe": {"rule": "mean"}}
    from wsp_worker.lens_scoring import scorer_for

    s = scorer_for(fn, np.zeros((3, 2), np.float32), np.array([0, 3]))
    assert type(s) is Scorer


def test_a_row_outside_is_refused(tmp_path: Path) -> None:
    b = _load(tmp_path, "jlens_watchlist")
    scorer = bundle_scorer(b)
    with pytest.raises(ScoringError):
        scorer.score(_fixed(b), [scorer.rows])
