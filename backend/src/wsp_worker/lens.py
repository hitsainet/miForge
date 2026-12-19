"""The J-Lens readout in the worker (feature 025; PD-025-6): the worker's own copy of
``wsp.weight_ops.lens`` (the worker imports nothing of the backend; ``tests/unit/wsp/
test_lens_math_pinned.py`` holds the two equal on a fixture). numpy only.

Readout of a residual ``h`` at a layer with lens ``J``: ``softmax(W_U · rms(J h) * final_norm)``;
``J = I`` is the logit lens and, on the final residual, the model's own output. A watchlist
concept's score on a token is the largest over layers of ``directions[c, l] · h_l``; it fires at
``score >= threshold[c]``.
"""

from __future__ import annotations

import numpy as np

LENS_LAYER_PREFIX = "lens_layer."
DEFAULT_EPS = 1e-5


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
    z = np.asarray(h, dtype=np.float64)
    if lens is not None:
        z = z @ np.asarray(lens, dtype=np.float64).T
    return log_softmax(rms_norm(z, scale, eps) @ np.asarray(unembedding, dtype=np.float64).T)


def kl_rows(model: np.ndarray, readout: np.ndarray) -> np.ndarray:
    return np.sum(np.exp(model) * (model - readout), axis=-1)


def watchlist_scores(h: np.ndarray, directions: np.ndarray) -> np.ndarray:
    per_layer = np.einsum(
        "tld,cld->tcl", np.asarray(h, np.float64), np.asarray(directions, np.float64)
    )
    return np.max(per_layer, axis=-1)
