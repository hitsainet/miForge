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
from dataclasses import dataclass
from typing import Any, Protocol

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


def _tensor(tensors: Mapping[str, Tensor], name: str) -> Tensor:
    """The stored tensor itself, never widened whole (the unembedding)."""
    t = tensors.get(name)
    if t is None:
        raise refuse("wsp_bundle_invalid", f"The lens bundle carries no {name} tensor.", name=name)
    return t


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
    ``activations`` is ``tokens x len(layers) x d``; ``final`` ``tokens x d`` (layers kind).
    The layers kind reads the unembedding a vocabulary slice at a time (:func:`kl_to_model`)."""
    kind = function.get("kind")
    n_rows = offsets.size - 1
    out = np.empty(len(rows), dtype=np.float32)
    if kind not in ("jlens_layers/v1", "jlens_watchlist/v1"):
        raise refuse("wsp_bundle_invalid", f"{kind!r} is not a J-Lens function kind.")
    if kind == "jlens_layers/v1" and final is None:
        raise refuse("wsp_bundle_invalid", "A jlens_layers bundle needs its final residuals.")
    spans: list[tuple[int, int]] = []
    for r in rows:
        r = int(r)
        if not 0 <= r < n_rows:
            raise refuse("wsp_bundle_invalid", f"function.parity names row {r}, past the rows.")
        spans.append((int(offsets[r]), int(offsets[r + 1])))
    if kind == "jlens_layers/v1":
        assert final is not None
        w_u = _tensor(tensors, "unembedding")
        scale, eps = _values(tensors, "final_norm"), lens_eps(function)
        lens = _values(tensors, f"{LENS_LAYER_PREFIX}{int(layers[0])}")
        live = [(lo, hi) for lo, hi in spans if hi > lo]
        kl = np.zeros(0)
        if live:
            pick = np.concatenate([np.arange(lo, hi) for lo, hi in live])
            got = kl_to_model(final[pick], [(activations[pick, 0, :], lens)], w_u, scale, eps)
            kl = got.kl[0]
        first = 0
        for i, (lo, hi) in enumerate(spans):
            if hi <= lo:
                out[i] = np.nan
                continue
            out[i] = np.float32(np.mean(kl[first : first + hi - lo]))
            first += hi - lo
    else:
        directions = _values(tensors, "watchlist_directions")
        for i, (lo, hi) in enumerate(spans):
            if hi <= lo:
                out[i] = np.nan
                continue
            out[i] = np.float32(np.max(watchlist_scores(activations[lo:hi], directions)[:, 0]))
    return out


# ----------------------------------------------------------------------------- chunked readout
#
# Production defect 2026-12-22 (run wsp_348d81458817): a Llama-3.1-8B lens repair was OOM-killed
# at 6 GiB because the readout held the whole unembedding (128,256 x 4,096) widened to float64
# (4.2 GB) and full ``tokens x vocab`` log-probability matrices. :func:`kl_to_model` keeps the
# unembedding in its stored dtype and widens one vocabulary slice at a time; the log-normalisers
# and the KL are accumulated in one streaming pass (running maximum, rescaled sums), all in
# float64, so a token's KL equals :func:`kl_rows` over :func:`readout_logprobs` to rounding.

#: At most this many vocabulary rows are widened at once ...
VOCAB_CHUNK_ROWS = 8192
#: ... and at most this many bytes of them as float64, so a wide model stays bounded too.
VOCAB_CHUNK_BYTES = 64 * 1024**2
#: One token block's float64 working arrays (its normalised inputs, and its logits for one
#: vocabulary slice) stay under this many bytes each.
TOKEN_BLOCK_BYTES = 128 * 1024**2
_WIDE = {"float16": np.float16, "float32": np.float32, "float64": np.float64}


class BitsTensor(Protocol):
    """A stored tensor as its dtype name and raw bits (the backend's ``Tensor``, the worker's
    ``WorkerTensor``): the unembedding is passed this way so that it is never widened whole."""

    @property
    def dtype(self) -> str: ...

    @property
    def bits(self) -> np.ndarray: ...


Unembedding = np.ndarray | BitsTensor


def unembedding_shape(u: Unembedding) -> tuple[int, int]:
    shape = u.shape if isinstance(u, np.ndarray) else u.bits.shape
    if len(shape) != 2:
        raise ValueError(f"the unembedding is vocab x d_model, got shape {tuple(shape)}")
    return int(shape[0]), int(shape[1])


def unembedding_rows(u: Unembedding, lo: int, hi: int) -> np.ndarray:
    """Rows ``lo:hi`` of the unembedding as float64 (exact for every stored dtype)."""
    if isinstance(u, np.ndarray):
        return np.asarray(u[lo:hi], dtype=np.float64)
    part = u.bits[lo:hi]
    if u.dtype == "bfloat16":
        return (part.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    return part.view(_WIDE[u.dtype]).astype(np.float64)


def vocab_chunk(d_model: int) -> int:
    """The vocabulary rows widened at once for a ``d_model``-wide unembedding."""
    return max(1, min(VOCAB_CHUNK_ROWS, VOCAB_CHUNK_BYTES // (8 * max(1, int(d_model)))))


def token_block(streams: int, d_model: int, chunk: int) -> int:
    """Tokens per block: ``streams x block x max(d_model, chunk)`` float64 under the bound."""
    return max(1, TOKEN_BLOCK_BYTES // (8 * max(1, streams) * max(1, d_model, chunk)))


@dataclass(frozen=True)
class Readouts:
    """:func:`kl_to_model`'s answer for ``R`` readouts over ``T`` tokens."""

    kl: np.ndarray  # R x T: KL(model || readout) per token
    model_top1: np.ndarray  # T: the model's most likely token (first index on a tie)
    read_top1: np.ndarray  # R x T: each readout's most likely token (first index on a tie)
    topk_hit: np.ndarray | None  # R x T: the model's top-1 is among the readout's top k


def kl_to_model(
    final: np.ndarray,
    readouts: Sequence[tuple[np.ndarray, np.ndarray | None]],
    unembedding: Unembedding,
    scale: np.ndarray,
    eps: float,
    *,
    k: int = 0,
    chunk_rows: int | None = None,
) -> Readouts:
    """Per token, ``KL(model || readout)`` for each ``(h, lens)`` in ``readouts`` (``lens`` None is
    the logit lens), where the model's distribution is the readout of ``final`` with ``J = I``.
    The unembedding is widened ``chunk_rows`` vocabulary rows at a time (default
    :func:`vocab_chunk`); nothing ``tokens x vocab`` is ever held. With ``k`` > 0 it also says, per
    readout and token, whether the model's top-1 token is among the readout's top ``k`` (ties at
    the k-th place are broken arbitrarily, as ``np.argsort`` broke them)."""
    vocab, d_model = unembedding_shape(unembedding)
    n_tokens, n_read = int(np.shape(final)[0]), len(readouts)
    chunk = max(1, int(chunk_rows)) if chunk_rows is not None else vocab_chunk(d_model)
    block = token_block(n_read + 1, d_model, chunk)
    scale64 = np.asarray(scale, dtype=np.float64)
    lenses = [None if j is None else np.asarray(j, dtype=np.float64) for _, j in readouts]
    kl = np.zeros((n_read, n_tokens))
    top1 = np.zeros((n_read + 1, n_tokens), dtype=np.int64)
    hit = np.zeros((n_read, n_tokens), dtype=bool) if k > 0 else None
    for t0 in range(0, n_tokens, block):
        t1 = min(n_tokens, t0 + block)
        z = np.empty((n_read + 1, t1 - t0, d_model))
        z[0] = rms_norm(np.asarray(final[t0:t1], dtype=np.float64), scale64, eps)
        for r, (h, _) in enumerate(readouts):
            x = np.asarray(h[t0:t1], dtype=np.float64)
            if lenses[r] is not None:
                x = x @ lenses[r].T  # type: ignore[union-attr]
            z[r + 1] = rms_norm(x, scale64, eps)
        peak = np.full((n_read + 1, t1 - t0), -np.inf)
        total = np.zeros((n_read + 1, t1 - t0))
        cross = np.zeros((n_read, t1 - t0))  # sum_v exp(a_v - peak_a) * (a_v - b_v)
        best = np.full((n_read + 1, t1 - t0), -np.inf)
        best_at = np.zeros((n_read + 1, t1 - t0), dtype=np.int64)
        kv = np.full((n_read, t1 - t0, k), -np.inf) if k > 0 else None
        ki = np.full((n_read, t1 - t0, k), -1, dtype=np.int64) if k > 0 else None
        for v0 in range(0, vocab, chunk):
            v1 = min(vocab, v0 + chunk)
            logits = z @ unembedding_rows(unembedding, v0, v1).T  # streams x block x chunk
            here = logits.max(axis=2)
            at = logits.argmax(axis=2)
            better = here > best
            best = np.where(better, here, best)
            best_at = np.where(better, at + v0, best_at)
            new_peak = np.maximum(peak, here)
            rescale = np.exp(peak - new_peak)
            weights = logits - new_peak[:, :, None]
            np.exp(weights, out=weights)
            total = total * rescale + weights.sum(axis=2)
            if n_read:
                gap = logits[0][None, :, :] - logits[1:]
                cross = cross * rescale[0][None, :] + np.einsum("tv,rtv->rt", weights[0], gap)
            peak = new_peak
            if kv is not None and ki is not None:
                # This slice's own top k first (a k-wide array), then merged with the running k.
                kk = min(k, v1 - v0)
                part = np.argpartition(-logits[1:], kk - 1, axis=2)[:, :, :kk]
                vals = np.concatenate([kv, np.take_along_axis(logits[1:], part, axis=2)], axis=2)
                idx = np.concatenate([ki, part + v0], axis=2)
                keep = np.argpartition(-vals, k - 1, axis=2)[:, :, :k]
                kv = np.take_along_axis(vals, keep, axis=2)
                ki = np.take_along_axis(idx, keep, axis=2)
        lse = peak + np.log(total)  # streams x block: each distribution's log-normaliser
        kl[:, t0:t1] = cross / total[0][None, :] - (lse[0][None, :] - lse[1:])
        top1[:, t0:t1] = best_at
        if hit is not None and ki is not None:
            hit[:, t0:t1] = np.any(ki == best_at[0][None, :, None], axis=2)
    return Readouts(kl=kl, model_top1=top1[0], read_top1=top1[1:], topk_hit=hit)
