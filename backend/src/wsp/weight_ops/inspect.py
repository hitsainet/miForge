"""Deterministic per-tensor statistics (FR-016.3, WR-4).

The response is canonical JSON (RFC 8785) with its sha256, so two calls on the same bundle return
byte-identical bodies. Quantiles use numpy's default (linear) method; singular values come from
``numpy.linalg.svd(compute_uv=False)`` in float64. For a probe it adds ``|w/std|`` (the effective
direction in raw activation space, the degenerate channels zeroed as the evaluator zeroes them) and
its
cosine with each 1-D tensor the request names.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from core.errors import refuse
from wsp.weight_ops.evaluator import EPS
from wsp.weight_ops.hashing import jcs_bytes, jcs_sha256
from wsp.weight_ops.lens import LENS_LAYER_PREFIX
from wsp.weight_ops.tensor import Tensor

#: 034 IC-1: kind -> (norms listed up to, singular values listed): the nonlinear kinds list none
#: of a tensor's norms and at most 8 singular values, so no weight row or column leaves (§6.3).
#: 034-B: a barrier head's sub-barriers are MLPs, held to the same rule.
SUMMARY_ONLY: dict[str, tuple[int, int]] = {"mlp_probe": (0, 8), "barrier_probe": (0, 8)}
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
TOP_SINGULAR = 32
#: Above this many entries the row and column norms are summarised by quantiles, not listed.
NORM_LIST_MAX = 4096


def _f(x: float) -> float | None:
    """A JSON-safe float: non-finite values are reported as null, never as NaN."""
    return float(x) if np.isfinite(x) else None


def _summary(values: np.ndarray) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "count": int(values.size),
            "finite": 0,
            "quantiles": None,
            "mean": None,
            "std": None,
        }
    qs = np.quantile(finite, QUANTILES)
    return {
        "count": int(values.size),
        "finite": int(finite.size),
        "quantiles": {f"{q:g}": _f(v) for q, v in zip(QUANTILES, qs, strict=True)},
        "mean": _f(finite.mean()),
        "std": _f(finite.std()),
    }


def _norms(
    values: np.ndarray, list_max: int = NORM_LIST_MAX
) -> list[float | None] | dict[str, Any]:
    if values.size <= list_max:
        return [_f(v) for v in values]
    return _summary(values)


#: Debt 2026-12-23: a tensor with more entries than this is never widened whole to float64 (an
#: 8B J-Lens bundle's unembedding is ~1.2e9 entries, 9.7 GB as float64): its statistics stream
#: row blocks of at most this many entries from the stored dtype, and its singular values come
#: from the float64 Gram matrix (columns x columns) accumulated block by block. Smaller tensors
#: keep the exact whole-array path, so their answers are byte-identical to before.
WHOLE_MAX_ENTRIES = 1 << 24
#: Entries widened to float64 at once on the streamed path (16 MiB per block).
BLOCK_ENTRIES = 1 << 21


def _rows64(t: Tensor, start: int, stop: int) -> np.ndarray:
    """Rows ``start:stop`` of a 2-D (or the entries of a 1-D) tensor as float64, from its bits."""
    return _widen(t.dtype, t.bits[start:stop])


def _widen(dtype: str, bits: np.ndarray) -> np.ndarray:
    """A slice of a tensor's bits as float64 (exact for every WSP dtype)."""
    if dtype == "bfloat16":
        return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    floats = {"float16": np.float16, "float32": np.float32, "float64": np.float64}[dtype]
    return np.ascontiguousarray(bits).view(floats).astype(np.float64)


def _narrow_values(t: Tensor) -> np.ndarray:
    """Every value, flat, in the narrowest float that holds it exactly (float32 for 16/32-bit
    dtypes, float64 for float64): what the quantiles sort, never a float64 copy of a big one."""
    if t.dtype == "bfloat16":
        wide = t.bits.reshape(-1).astype(np.uint32)
        wide <<= np.uint32(16)  # in place: one float32-sized copy, not two
        return wide.view(np.float32)
    if t.dtype == "float16":
        return t.bits.reshape(-1).view(np.float16).astype(np.float32)
    return t.bits.reshape(-1).view(np.float32 if t.dtype == "float32" else np.float64).copy()


def _streamed_summary(t: Tensor, block: int) -> tuple[dict[str, Any], bool, float]:
    """``_summary`` of a big tensor, plus (all finite?, sum of squares): float64 accumulations
    over row blocks; the quantiles from one sorted narrow copy (linear method, as numpy's)."""
    rows = t.shape[0] if t.shape else 1
    count = finite_count = 0
    total = squares = 0.0
    for start in range(0, rows, block):
        v = _rows64(t, start, start + block).reshape(-1)
        count += v.size
        ok = v[np.isfinite(v)]
        finite_count += ok.size
        total += float(ok.sum())
        squares += float((ok * ok).sum())
    all_finite = finite_count == count
    if finite_count == 0:
        return (
            {"count": count, "finite": 0, "quantiles": None, "mean": None, "std": None},
            False,
            0.0,
        )
    mean = total / finite_count
    centred = 0.0
    for start in range(0, rows, block):
        v = _rows64(t, start, start + block).reshape(-1)
        ok = v[np.isfinite(v)] - mean
        centred += float((ok * ok).sum())
    narrow = _narrow_values(t)
    if not all_finite:
        narrow = narrow[np.isfinite(narrow)]
    narrow.sort()
    qs: dict[str, float | None] = {}
    for q in QUANTILES:
        pos = q * (narrow.size - 1)
        lo = int(np.floor(pos))
        hi = min(lo + 1, narrow.size - 1)
        a, b = float(narrow[lo]), float(narrow[hi])
        qs[f"{q:g}"] = _f(a + (b - a) * (pos - lo))
    summary = {
        "count": count,
        "finite": finite_count,
        "quantiles": qs,
        "mean": _f(mean),
        "std": _f(float(np.sqrt(centred / finite_count))),
    }
    return summary, all_finite, squares


def _streamed_stats(
    name: str, t: Tensor, list_max: int = NORM_LIST_MAX, top: int = TOP_SINGULAR
) -> dict[str, Any]:
    width = int(np.prod(t.shape[1:], dtype=np.int64)) if len(t.shape) > 1 else 1
    block = max(1, BLOCK_ENTRIES // max(1, width))
    summary, all_finite, squares = _streamed_summary(t, block)
    out: dict[str, Any] = {
        "name": name,
        "shape": list(t.shape),
        "dtype": t.dtype,
        "sha256": t.sha256,
        "values": summary,
        "l2_norm": _f(float(np.sqrt(squares))) if all_finite else None,
    }
    if len(t.shape) == 2 and all_finite:
        rows, cols = t.shape
        row_norms = np.empty(rows, dtype=np.float64)
        col_squares = np.zeros(cols, dtype=np.float64)
        small = min(rows, cols)
        gram = np.zeros((small, small), dtype=np.float64)
        for start in range(0, rows, block):
            v = _rows64(t, start, start + block)
            row_norms[start : start + v.shape[0]] = np.sqrt((v * v).sum(axis=1))
            col_squares += (v * v).sum(axis=0)
            if cols <= rows:
                gram += v.T @ v
        if cols > rows:  # a wide matrix: A A^T (rows x rows), over column blocks
            step = max(1, BLOCK_ENTRIES // max(1, rows))
            for start in range(0, cols, step):
                c = _widen(t.dtype, t.bits[:, start : start + step])
                gram += c @ c.T
        out["row_norms"] = _norms(row_norms, list_max)
        out["column_norms"] = _norms(np.sqrt(col_squares), list_max)
        eig = np.linalg.eigvalsh(gram)[::-1]
        out["singular_values"] = [_f(float(np.sqrt(max(e, 0.0)))) for e in eig[:top]]
    return out


def tensor_stats(
    name: str, t: Tensor, list_max: int = NORM_LIST_MAX, top: int = TOP_SINGULAR
) -> dict[str, Any]:
    """One tensor's statistics. ``list_max``/``top``: how many row/column norms are listed (else
    summarised) and how many singular values; a nonlinear head's tensors list none (034 §6.3)."""
    if t.size > WHOLE_MAX_ENTRIES:
        return _streamed_stats(name, t, list_max, top)
    v = t.values64()
    out: dict[str, Any] = {
        "name": name,
        "shape": list(t.shape),
        "dtype": t.dtype,
        "sha256": t.sha256,
        "values": _summary(v.reshape(-1)),
        "l2_norm": _f(float(np.linalg.norm(v.reshape(-1)))) if np.isfinite(v).all() else None,
    }
    if v.ndim == 2 and np.isfinite(v).all():
        out["row_norms"] = _norms(np.linalg.norm(v, axis=1), list_max)
        out["column_norms"] = _norms(np.linalg.norm(v, axis=0), list_max)
        singular = np.linalg.svd(v, compute_uv=False)
        out["singular_values"] = [_f(s) for s in singular[:top]]
    return out


#: Feature 034 (FTDD §6.3): the nonlinear kinds' answers list no weight row or column: per
#: tensor the norms are summarised and at most ``MLP_TOP_SINGULAR`` singular values are listed.
MLP_TOP_SINGULAR = 8
MLP_QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)
_MLP_LAYER = re.compile(r"^layers\.(0|[1-9][0-9]*)\.weight$")


def _quantiles(values: np.ndarray) -> dict[str, float | None] | None:
    if values.size == 0 or not np.isfinite(values).all():
        return None
    qs = np.quantile(values, MLP_QUANTILES)
    return {f"{q:g}": _f(v) for q, v in zip(MLP_QUANTILES, qs, strict=True)}


def _mlp(tensors: dict[str, Tensor]) -> dict[str, Any] | None:
    """FR-034.9: per layer of an MLP head, its shape, weight and bias norms, the top 8 singular
    values, the quantiles of the units' incoming (rows of ``W_i``) and outgoing (columns of
    ``W_{i+1}``) norms, and how many units have every incoming or every outgoing weight zero.
    Summaries only: no list is longer than 8."""
    depth = sorted(int(m.group(1)) for n in tensors if (m := _MLP_LAYER.match(n)))
    if not depth:
        return None
    layers: list[dict[str, Any]] = []
    for i in depth:
        w = tensors[f"layers.{i}.weight"].values64()
        if w.ndim != 2:
            continue
        b = tensors.get(f"layers.{i}.bias")
        nxt = tensors.get(f"layers.{i + 1}.weight")
        out_w = nxt.values64() if nxt is not None else None
        finite = bool(np.isfinite(w).all())
        incoming = np.linalg.norm(w, axis=1)
        outgoing = (
            np.linalg.norm(out_w, axis=0)
            if out_w is not None and out_w.ndim == 2 and out_w.shape[1] == w.shape[0]
            else None
        )
        layers.append(
            {
                "index": i,
                "shape": list(w.shape),
                "weight_norm": _f(float(np.linalg.norm(w))),
                "bias_norm": None if b is None else _f(float(np.linalg.norm(b.values64()))),
                "singular_values": (
                    [_f(x) for x in np.linalg.svd(w, compute_uv=False)[:MLP_TOP_SINGULAR]]
                    if finite
                    else None
                ),
                "incoming_norm_quantiles": _quantiles(incoming),
                "outgoing_norm_quantiles": None if outgoing is None else _quantiles(outgoing),
                "zero_incoming": int(np.count_nonzero(~(w != 0).any(axis=1))),
                "zero_outgoing": (
                    None
                    if outgoing is None
                    else int(np.count_nonzero(~np.any(np.asarray(out_w) != 0, axis=0)))
                ),
            }
        )
    return {"layers": layers}


_BARRIER_PREFIX = re.compile(r"^barrier\.(0|[1-9][0-9]*)\.")


def _barrier(tensors: dict[str, Tensor], function: dict[str, Any] | None) -> dict[str, Any] | None:
    """FR-034.9 (FTDD 6.3): per sub-barrier k, the ``mlp`` block of that sub-barrier (its tensors
    with the ``barrier.<k>.`` prefix taken off), named from the function block's ``barriers``
    list, plus the head's ``k``, ``kappa``, ``delta`` and ``merge``. Summaries only, as ``mlp``.
    None when the bundle has no ``barrier.<k>.`` tensor."""
    ks = sorted({int(m.group(1)) for n in tensors if (m := _BARRIER_PREFIX.match(n))})
    if not ks:
        return None
    block = (function or {}).get("barrier") or {}
    listed = block.get("barriers")
    names: list[Any] = listed if isinstance(listed, list) else []
    subs: list[dict[str, Any]] = []
    for k in ks:
        prefix = f"barrier.{k}."
        sub = _mlp({n[len(prefix) :]: t for n, t in tensors.items() if n.startswith(prefix)})
        subs.append(
            {
                "index": k,
                "name": names[k] if k < len(names) and isinstance(names[k], str) else None,
                "layers": [] if sub is None else sub["layers"],
            }
        )

    def number(key: str) -> float | None:
        value = block.get(key)
        return _f(float(value)) if isinstance(value, int | float) else None

    merge = block.get("merge")
    return {
        "k": len(ks),
        "kappa": number("kappa"),
        "delta": number("delta"),
        "merge": merge if isinstance(merge, str) else None,
        "barriers": subs,
    }


def inspect_tensors(
    tensors: dict[str, Tensor],
    *,
    bundle_kind: str = "linear_probe",
    cosine_with: list[str] | None = None,
    function: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The inspect report: one entry per tensor, sorted by name, and a probe block for a probe.
    ``function`` is the bundle manifest's function block (034-B: a barrier's ``kappa``,
    ``delta``, ``merge`` and sub-barrier names come from it)."""
    limits = SUMMARY_ONLY.get(bundle_kind, (NORM_LIST_MAX, TOP_SINGULAR))
    report: dict[str, Any] = {
        "tensors": [tensor_stats(name, tensors[name], *limits) for name in sorted(tensors)],
    }
    if bundle_kind == "linear_probe" and "weight" in tensors:
        w = tensors["weight"].values64().reshape(-1)
        effective = w.copy()
        if "std" in tensors:
            std = tensors["std"].values64().reshape(-1)
            degenerate = np.abs(std) <= EPS
            effective = np.where(degenerate, 0.0, w / np.where(degenerate, 1.0, std))
        norm = float(np.linalg.norm(effective))
        cosines: dict[str, float | None] = {}
        for other in cosine_with or []:
            if other not in tensors:
                raise refuse("wsp_bundle_invalid", f"Tensor {other!r} is not in the bundle.")
            o = tensors[other].values64().reshape(-1)
            if o.shape != effective.shape:
                raise refuse(
                    "wsp_bundle_invalid",
                    f"Tensor {other!r} has {o.size} entries; the effective direction has "
                    f"{effective.size}.",
                )
            denominator = norm * float(np.linalg.norm(o))
            cosines[other] = _f(float(effective @ o) / denominator) if denominator > 0 else None
        report["probe"] = {"effective_norm": _f(norm), "cosine_with": cosines}
    lens_layers = {
        name: tensors[name]
        for name in tensors
        if name.startswith(LENS_LAYER_PREFIX) and len(tensors[name].shape) == 2
    }
    if lens_layers:
        report["lens"] = {
            "layers": [
                _lens_layer(n, t)
                for n, t in sorted(
                    lens_layers.items(), key=lambda kv: int(kv[0][len(LENS_LAYER_PREFIX) :])
                )
            ]
        }
    if "watchlist_directions" in tensors:
        report["watchlist"] = _watchlist(tensors)
    if bundle_kind in SUMMARY_ONLY:
        mlp = _mlp(tensors)
        if mlp is not None:
            report["mlp"] = mlp
        barrier = _barrier(tensors, function)
        if barrier is not None:
            report["barrier"] = barrier
    return report


#: Top concept pairs listed by cosine in a watchlist's inspect block.
TOP_PAIRS = 10


def _lens_layer(name: str, t: Tensor) -> dict[str, Any]:
    """Feature 025 (FR-025.5): a lens layer's distance from the identity (the logit lens) and its
    condition number; its spectrum is in its tensor entry."""
    j = t.values64()
    if not np.isfinite(j).all() or j.shape[0] != j.shape[1]:
        return {
            "name": name,
            "distance_from_identity": None,
            "relative_distance": None,
            "condition_number": None,
        }
    eye = np.eye(j.shape[0])
    distance = float(np.linalg.norm(j - eye))
    singular = np.linalg.svd(j, compute_uv=False)
    smallest = float(singular[-1])
    return {
        "name": name,
        "distance_from_identity": _f(distance),
        "relative_distance": _f(distance / float(np.linalg.norm(eye))),
        "condition_number": _f(float(singular[0]) / smallest) if smallest > 0 else None,
    }


def _watchlist(tensors: dict[str, Tensor]) -> dict[str, Any]:
    """Feature 025 (FR-025.5): cosines between concept directions, per layer, as a summary (max,
    mean, the top pairs by index), never the vectors; and the thresholds' summary."""
    d = tensors["watchlist_directions"].values64()
    if d.ndim != 3:
        raise refuse("wsp_bundle_invalid", "watchlist_directions is concepts x layers x d_model.")
    out: list[dict[str, Any]] = []
    for layer in range(d.shape[1]):
        v = d[:, layer, :]
        norms = np.linalg.norm(v, axis=1)
        safe = np.where(norms > 0, norms, 1.0)
        cos = (v / safe[:, None]) @ (v / safe[:, None]).T
        iu = np.triu_indices(d.shape[0], k=1)
        pairs = cos[iu]
        order = np.argsort(-np.abs(pairs))[:TOP_PAIRS]
        out.append(
            {
                "layer_index": layer,
                "max_abs_cosine": _f(float(np.max(np.abs(pairs)))) if pairs.size else None,
                "mean_abs_cosine": _f(float(np.mean(np.abs(pairs)))) if pairs.size else None,
                "top_pairs": [
                    {"a": int(iu[0][k]), "b": int(iu[1][k]), "cosine": _f(float(pairs[k]))}
                    for k in order
                ],
            }
        )
    block: dict[str, Any] = {"concepts": int(d.shape[0]), "per_layer": out}
    if "watchlist_thresholds" in tensors:
        block["thresholds"] = _summary(tensors["watchlist_thresholds"].values64().reshape(-1))
    return block


def inspect_response(tensors: dict[str, Tensor], **kwargs: Any) -> tuple[bytes, str]:
    """``(canonical body, its sha256)``. The bytes are what the route returns, unchanged."""
    report = inspect_tensors(tensors, **kwargs)
    return jcs_bytes(report), jcs_sha256(report)
