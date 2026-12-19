"""Feature 025 (FTASKS 4.4): the worker engine's row scorer for the J-Lens function kinds, the
lens counterpart of :class:`wsp_worker.scoring.Scorer` (same ``rows``, ``tokens``, ``score``), so a
program's ``support.score`` and ``test_program`` work on a lens bundle.

- ``jlens_watchlist/v1``: a row's score is the largest, over its tokens and the concepts, of a
  concept's score minus its threshold, so a row fires (``score >= 0``) exactly when one of its
  tokens clears one concept's threshold (``lens.watchlist_scores``; the scoring answer's
  ``row_fired``). Labelled like a probe's row.
- ``jlens_layers/v1``: a row's score is minus the mean, over its tokens and the bundle's layers, of
  KL(model output || lens readout): higher is a more faithful lens. A diagnostic only: the held-out
  verdict is miWorkbench's checks (PD-025-7 as amended).

numpy only, like the rest of the worker.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from wsp_worker import lens as lens_math
from wsp_worker.scoring import Scorer, ScoringError

LENS_FUNCTION_KINDS = ("jlens_layers/v1", "jlens_watchlist/v1")


class LensScorer:
    """Row scores of a J-Lens function over the practice activations (tokens x layers x d)."""

    def __init__(
        self,
        function: Mapping[str, Any],
        activations: np.ndarray,
        offsets: np.ndarray,
        *,
        final: np.ndarray | None,
        layers: Sequence[int],
    ) -> None:
        kind = function.get("kind")
        if kind not in LENS_FUNCTION_KINDS:
            raise ScoringError(f"function kind {kind!r} is not a J-Lens kind")
        if kind == "jlens_layers/v1" and final is None:
            raise ScoringError("a jlens_layers bundle needs its final residuals")
        self.kind = str(kind)
        self.rule = self.kind  # no linear-probe rule: equivalence never applies
        eps = (function.get("jlens") or {}).get("eps")
        self.eps = lens_math.DEFAULT_EPS if eps is None else float(eps)
        self._activations = activations
        self._final = final
        self.layers = tuple(int(n) for n in layers)
        self.offsets = np.asarray(offsets, dtype=np.int64)

    @property
    def rows(self) -> int:
        return int(self.offsets.size) - 1

    def _check(self, chosen: np.ndarray) -> None:
        if chosen.size and (chosen.min() < 0 or chosen.max() >= self.rows):
            bad = int(chosen[(chosen < 0) | (chosen >= self.rows)][0])
            raise ScoringError(f"row {bad} is outside the {self.rows} practice rows")

    def tokens(self, row: int) -> np.ndarray:
        if not 0 <= row < self.rows:
            raise ScoringError(f"row {row} is outside the {self.rows} practice rows")
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        return np.array(self._activations[start:end], dtype=np.float64)

    def _row(self, tensors: Mapping[str, np.ndarray], row: int) -> float:
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        if end <= start:
            raise ScoringError("a practice row has no tokens, so it has no score")
        h = np.asarray(self._activations[start:end], dtype=np.float64)
        if self.kind == "jlens_watchlist/v1":
            directions = np.asarray(tensors["watchlist_directions"], dtype=np.float64)
            thresholds = np.asarray(tensors["watchlist_thresholds"], dtype=np.float64)
            margins = lens_math.watchlist_scores(h, directions) - thresholds[None, :]
            return float(margins.max())
        assert self._final is not None
        w_u, scale = tensors["unembedding"], tensors["final_norm"]
        final = np.asarray(self._final[start:end], dtype=np.float64)
        model = lens_math.readout_logprobs(final, None, w_u, scale, self.eps)
        kls = [
            lens_math.kl_rows(
                model,
                lens_math.readout_logprobs(
                    h[:, i, :], tensors[f"{lens_math.LENS_LAYER_PREFIX}{n}"], w_u, scale, self.eps
                ),
            ).mean()
            for i, n in enumerate(self.layers)
        ]
        return -float(np.mean(kls))

    def score(
        self, tensors: Mapping[str, np.ndarray], rows: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        """float32 row scores for ``rows`` (any order, repeats allowed)."""
        chosen = np.asarray(rows, dtype=np.int64).reshape(-1)
        self._check(chosen)
        return np.asarray([self._row(tensors, int(r)) for r in chosen], dtype=np.float32)


def scorer_for(
    function: Mapping[str, Any],
    activations: np.ndarray,
    offsets: np.ndarray,
    *,
    final: np.ndarray | None = None,
    layers: Sequence[int] | None = None,
) -> Scorer | LensScorer:
    """The bundle function's scorer: the probe :class:`Scorer`, or a :class:`LensScorer` for a
    J-Lens function kind."""
    if function.get("kind") in LENS_FUNCTION_KINDS:
        return LensScorer(function, activations, offsets, final=final, layers=layers or ())
    return Scorer(function, activations, offsets)


def bundle_scorer(bundle: Any) -> Scorer | LensScorer:
    """:func:`scorer_for` over a loaded bundle's practice files."""
    manifest = bundle.manifest
    return scorer_for(
        manifest["function"],
        bundle.practice.activations,
        bundle.practice.arrays["practice_offsets"],
        final=bundle.practice.final,
        layers=manifest["identity"].get("layers"),
    )
