"""The J-Lens function, restated in numpy (feature 025; FR-025.1, PD-025-6; FTDD §6.2).

miForge re-implements a lens bundle's function so that it can check the bundle rather than trust it,
as :mod:`wsp.weight_ops.evaluator` does for a probe. The definition is the J-Lens readout
(miWorkbench 056 FTDD §4): for a layer ``L`` with lens matrix ``J_L`` (``lens_layer.<L>``,
``d_model x d_model``), the readout of a residual ``h`` is ``softmax(W_U · norm(J_L h))``; the
logit lens is the same with ``J = I``; the model's own output is ``softmax(W_U · norm(h_final))``.
``W_U`` is the bundle's ``unembedding`` (``vocab x d_model``) and ``norm`` the root-mean-square
normalisation with the bundle's ``final_norm`` as its scale (the producer bakes any model-specific
offset into that scale, so nothing here depends on the model) and ``function.jlens.eps``.

A watchlist concept's score on a token is the largest, over the bundle's layers, of
``watchlist_directions[c, l] · h_l``; the concept fires at ``score >= watchlist_thresholds[c]``.

**Parity** (``function.parity``) on the lens kinds: for ``jlens_layers``, a row's score is the mean
over its tokens of ``KL(model || readout)`` at the first layer of ``identity.layers``; for
``jlens_watchlist``, the largest score of concept 0 over the row's tokens. Arithmetic is float64,
the row score rounded to float32. The worker's copy (``wsp_worker.lens``) is pinned equal to this
module by ``tests/unit/wsp/test_lens_math_pinned.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from core.errors import refuse
from wsp.weight_ops.tensor import Tensor

DEFAULT_EPS = 1e-5
#: ``wsp.models.LENS_LAYER_PREFIX`` (weight_ops imports nothing from the database layer; a test
#: pins the two equal).
LENS_LAYER_PREFIX = "lens_layer."


def rms_norm(x: np.ndarray, scale: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out: np.ndarray = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * scale
    return out


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    out: np.ndarray = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return out


def readout_logprobs(
    h: np.ndarray, lens: np.ndarray | None, unembedding: np.ndarray, scale: np.ndarray, eps: float
) -> np.ndarray:
    """Log-probabilities of the readout of residuals ``h`` (``tokens x d``); ``lens`` None is the
    logit lens (``J = I``) and, given the final residual, the model's own output."""
    z = np.asarray(h, dtype=np.float64)
    if lens is not None:
        z = z @ np.asarray(lens, dtype=np.float64).T
    return log_softmax(rms_norm(z, scale, eps) @ np.asarray(unembedding, dtype=np.float64).T)


def kl_rows(model: np.ndarray, readout: np.ndarray) -> np.ndarray:
    """``KL(model || readout)`` per token, from log-probabilities."""
    return np.sum(np.exp(model) * (model - readout), axis=-1)


def watchlist_scores(h: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """``tokens x concepts``: per concept, the largest over layers of ``directions[c, l] · h_l``;
    ``h`` is ``tokens x layers x d``, ``directions`` ``concepts x layers x d``."""
    per_layer = np.einsum(
        "tld,cld->tcl", np.asarray(h, np.float64), np.asarray(directions, np.float64)
    )
    return np.max(per_layer, axis=-1)


def _values(tensors: Mapping[str, Tensor], name: str) -> np.ndarray:
    t = tensors.get(name)
    if t is None:
        raise refuse("wsp_bundle_invalid", f"The lens bundle carries no {name} tensor.", name=name)
    return t.values64()


def lens_eps(function: Mapping[str, Any]) -> float:
    block = function.get("jlens") or {}
    eps = block.get("eps")
    return DEFAULT_EPS if eps is None else float(eps)


def score_lens_rows(
    function: Mapping[str, Any],
    tensors: Mapping[str, Tensor],
    layers: Sequence[int],
    activations: np.ndarray,
    final: np.ndarray | None,
    offsets: np.ndarray,
    rows: Sequence[int],
) -> np.ndarray:
    """The parity score of each row in ``rows`` (see the module docstring), as float32.
    ``activations`` is ``tokens x len(layers) x d``; ``final`` ``tokens x d`` (layers kind)."""
    kind = function.get("kind")
    n_rows = offsets.size - 1
    out = np.empty(len(rows), dtype=np.float32)
    if kind == "jlens_layers/v1":
        if final is None:
            raise refuse("wsp_bundle_invalid", "A jlens_layers bundle needs its final residuals.")
        w_u, scale, eps = (
            _values(tensors, "unembedding"),
            _values(tensors, "final_norm"),
            lens_eps(function),
        )
        lens = _values(tensors, f"{LENS_LAYER_PREFIX}{int(layers[0])}")
    elif kind == "jlens_watchlist/v1":
        directions = _values(tensors, "watchlist_directions")
    else:
        raise refuse("wsp_bundle_invalid", f"{kind!r} is not a J-Lens function kind.")
    for i, r in enumerate(rows):
        r = int(r)
        if not 0 <= r < n_rows:
            raise refuse("wsp_bundle_invalid", f"function.parity names row {r}, past the rows.")
        lo, hi = int(offsets[r]), int(offsets[r + 1])
        if hi <= lo:
            out[i] = np.nan
            continue
        if kind == "jlens_layers/v1":
            assert final is not None
            model = readout_logprobs(final[lo:hi], None, w_u, scale, eps)
            read = readout_logprobs(activations[lo:hi, 0, :], lens, w_u, scale, eps)
            out[i] = np.float32(np.mean(kl_rows(model, read)))
        else:
            out[i] = np.float32(np.max(watchlist_scores(activations[lo:hi], directions)[:, 0]))
    return out
