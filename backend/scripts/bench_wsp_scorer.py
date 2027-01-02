"""Benchmark the WSP worker's scorer: the old per-row loop against the vectorised one (2026-11-21).

Run ``wsp_cb092cedad97`` (a 4,257,928-token x 4096 fp16 practice set) spent about three minutes in
every observation tool. This script builds a synthetic practice memmap of the same shape per token
(``--tokens`` x ``--d-model`` fp16, rows of ~127 tokens as in that bundle), then times:

- ``old``: ``tests/support/wsp_old_scorer.OldScorer`` (the scorer before the fix), all rows;
- ``new-cold``: the new scorer, page cache dropped for the file first (``POSIX_FADV_DONTNEED``),
  so every page comes from disk, as on a worker whose 6 GiB cannot hold a 35 GB bundle;
- ``new-warm``: a fresh scorer (empty cache) with the file in the page cache: the CPU cost;
- ``new-cached``: the same head again (the cache hit a repeated tool call gets);
- ``tool-old`` / ``tool-new``: ``practice_metrics`` (the bar on the train split, then the split's
  rows: the two scorings one tool makes) through each scorer, warm.

``--kind mlp_probe`` (feature 034, FTDD §9) times an MLP head of hidden ``--widths`` (no model
named: ``--d``/``--d-model``, ``--widths`` and ``--rows`` or ``--tokens`` are the only sizes) beside
the linear head on the same practice set: ``mlp_*`` keys are the MLP scorer cold, warm and cached,
and ``practice_metrics`` through it (``tool_mlp_s``); ``tool_new_s`` is the linear figure, the
"before". The CPU count (``affinity``, ``available_cpus``) is in the output.

``--kind barrier_probe`` (feature 034-B, FTASKS 11.6) times a barrier head of ``--k`` sub-barriers,
each an MLP of hidden ``--widths`` over ONE shared standardisation, composed by ``--merge`` (no
model named), beside the linear head on the same practice set: ``barrier_*`` keys are the barrier
scorer cold, warm and cached; ``tool_barrier_s`` is ``barrier_rates`` on an unedited head (one
scoring, the parent's a cache hit) and ``tool_barrier_edit_s`` on a head with ONE sub-barrier
edited (the editor's loop: the parent cached, the edited head scored); ``per_barrier_over_linear``
is the warm score over K times the linear head's, the figure ``capacity.KIND_COST_RATIO`` holds.

Emulate a pod's CPU limit with ``taskset``: ``taskset -c 0,1 python ... --workers 2``. Run from
``backend/`` with ``PYTHONPATH=src:.``. Prints one JSON object. The data file is kept between runs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from tests.support.wsp_old_scorer import OldScorer

from wsp_worker import observation_tools as ot
from wsp_worker.scoring import Scorer, available_cpus

MEAN_ROW_TOKENS = 4_257_928 / 33_550  # the incident bundle's tokens per row


def build(path: Path, tokens: int, d_model: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lengths = np.maximum(1, rng.exponential(MEAN_ROW_TOKENS, size=int(tokens / 100)).astype(int))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    offsets = offsets[offsets <= tokens]
    offsets[-1] = tokens
    expected = tokens * d_model * 2
    if not path.exists() or path.stat().st_size != expected:
        mm = np.memmap(path, dtype=np.float16, mode="w+", shape=(tokens, d_model))
        shift = rng.normal(size=d_model).astype(np.float32) * 3
        for start in range(0, tokens, 8192):
            n = min(8192, tokens - start)
            block = rng.standard_normal((n, d_model), dtype=np.float32) * 2 + shift
            mm[start : start + n] = block.astype(np.float16)
        mm.flush()
        del mm
    return offsets.astype(np.int64)


def drop_cache(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def head(d_model: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 1)
    std = rng.uniform(1.5, 2.5, size=d_model)
    std[5] = 0.0
    return {
        "weight": rng.normal(size=d_model) * 0.05,
        "bias": np.array([0.1]),
        "mean": rng.normal(size=d_model) * 3,
        "std": std,
        "attention_query": rng.normal(size=d_model) * 0.02,
    }


def mlp_head(d_model: int, widths: list[int], seed: int) -> dict[str, np.ndarray]:
    """An ``mlp_probe/v1`` head over :func:`head`'s standardisation: ``widths`` hidden layers."""
    rng = np.random.default_rng(seed + 2)
    linear = head(d_model, seed)
    out = {k: linear[k] for k in ("mean", "std", "attention_query")}
    previous = d_model
    for i, width in enumerate([*widths, 1]):
        out[f"layers.{i}.weight"] = rng.normal(size=(width, previous)) / np.sqrt(previous)
        out[f"layers.{i}.bias"] = rng.normal(size=width) * 0.1
        previous = width
    return out


def barrier_head(d_model: int, k: int, widths: list[int], seed: int) -> dict[str, np.ndarray]:
    """A ``barrier_probe/v1`` head: ``k`` sub-barriers (``widths`` hidden layers each) over
    :func:`head`'s standardisation, tensors named ``barrier.<k>.layers.<i>.*``."""
    rng = np.random.default_rng(seed + 3)
    linear = head(d_model, seed)
    out = {key: linear[key] for key in ("mean", "std")}
    for kk in range(k):
        previous = d_model
        for i, width in enumerate([*widths, 1]):
            out[f"barrier.{kk}.layers.{i}.weight"] = rng.normal(size=(width, previous)) / np.sqrt(
                previous
            )
            out[f"barrier.{kk}.layers.{i}.bias"] = rng.normal(size=width) * 0.1
            previous = width
    return out


def timed(fn: Any) -> tuple[float, Any]:
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


def view_for(scorer: Any, rows: int) -> ot.PracticeView:
    validation = np.zeros(rows, dtype=bool)
    validation[::5] = True
    labels = (np.arange(rows) % 3 == 0).astype(np.int8)
    return ot.PracticeView(scorer, labels, validation, np.zeros(rows, bool), target_fpr=0.01)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=500_000)
    p.add_argument("--d-model", "--d", dest="d_model", type=int, default=4096)
    p.add_argument(
        "--kind", choices=("linear_probe", "mlp_probe", "barrier_probe"), default="linear_probe"
    )
    p.add_argument("--widths", default="256", help="hidden widths, comma separated (mlp, barrier)")
    p.add_argument("--k", type=int, default=3, help="sub-barriers (barrier_probe)")
    p.add_argument("--merge", choices=("lse", "min"), default="lse")
    p.add_argument("--activation", default="gelu")
    p.add_argument("--rows", type=int, default=None, help="practice rows (sets --tokens)")
    p.add_argument("--rule", default="max")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--skip-old", action="store_true")
    args = p.parse_args()
    if args.rows is not None:
        args.tokens = max(1, int(args.rows * MEAN_ROW_TOKENS))
    offsets = build(args.data, args.tokens, args.d_model, 0)
    rows = int(offsets.size - 1)
    function = {"kind": "linear_probe/v1", "linear_probe": {"rule": args.rule, "params": {}}}
    h = head(args.d_model, 0)
    every = np.arange(rows)

    def memmap() -> np.ndarray:
        return np.memmap(args.data, dtype=np.float16, mode="r", shape=(args.tokens, args.d_model))

    out: dict[str, Any] = {
        "tokens": args.tokens,
        "d_model": args.d_model,
        "rows": rows,
        "rule": args.rule,
        "workers": args.workers,
        "affinity": len(os.sched_getaffinity(0)),
        "available_cpus": available_cpus(),
        "kind": args.kind,
    }
    drop_cache(args.data)
    cold = Scorer(function, memmap(), offsets, workers=args.workers)
    out["new_cold_s"], new_scores = timed(lambda: cold.score(h, every))
    warm = Scorer(function, memmap(), offsets, workers=args.workers)
    out["new_warm_s"], _ = timed(lambda: warm.score(h, every))
    out["new_cached_s"], _ = timed(lambda: warm.score({k: v.copy() for k, v in h.items()}, every))
    fresh = Scorer(function, memmap(), offsets, workers=args.workers)
    ctx_new = ot.Context(view_for(fresh, rows), lambda: dict(h), dict(h), seed=1)
    out["tool_new_s"], _ = timed(lambda: ot.practice_metrics(ctx_new, split="validation"))
    out["tool_new_cached_s"], _ = timed(lambda: ot.practice_metrics(ctx_new, split="validation"))
    if args.kind == "mlp_probe":
        widths = [int(w) for w in args.widths.split(",") if w]
        mlp_fn = {
            "kind": "mlp_probe/v1",
            "mlp_probe": {
                "rule": args.rule,
                "params": {},
                "activation": args.activation,
                "widths": widths,
                "norm": "none",
                "norm_eps": 1e-5,
            },
        }
        m = mlp_head(args.d_model, widths, 0)
        out["widths"] = widths
        drop_cache(args.data)
        mcold = Scorer(mlp_fn, memmap(), offsets, workers=args.workers)
        out["mlp_cold_s"], _ = timed(lambda: mcold.score(m, every))
        mwarm = Scorer(mlp_fn, memmap(), offsets, workers=args.workers)
        out["mlp_warm_s"], _ = timed(lambda: mwarm.score(m, every))
        out["mlp_cached_s"], _ = timed(lambda: mwarm.score(m, every))
        mfresh = Scorer(mlp_fn, memmap(), offsets, workers=args.workers)
        ctx_mlp = ot.Context(view_for(mfresh, rows), lambda: dict(m), dict(m), seed=1)
        out["tool_mlp_s"], _ = timed(lambda: ot.practice_metrics(ctx_mlp, split="validation"))
        out["mlp_over_linear_tool"] = round(out["tool_mlp_s"] / max(out["tool_new_s"], 1e-9), 2)
    if args.kind == "barrier_probe":
        widths = [int(w) for w in args.widths.split(",") if w]
        bar_fn = {
            "kind": "barrier_probe/v1",
            "barrier": {
                "activation": args.activation,
                "widths": widths,
                "norm": "none",
                "norm_eps": 1e-5,
                "barriers": [str(i) for i in range(args.k)],
                "kappa": 20.0,
                "delta": 0.0,
                "merge": args.merge,
            },
        }
        b = barrier_head(args.d_model, args.k, widths, 0)
        out.update({"widths": widths, "k": args.k, "merge": args.merge})
        drop_cache(args.data)
        bcold = Scorer(bar_fn, memmap(), offsets, workers=args.workers)
        out["barrier_cold_s"], _ = timed(lambda: bcold.score(b, every))
        bwarm = Scorer(bar_fn, memmap(), offsets, workers=args.workers)
        out["barrier_warm_s"], _ = timed(lambda: bwarm.score(b, every))
        out["barrier_cached_s"], _ = timed(lambda: bwarm.barrier_scores(b, every))
        bfresh = Scorer(bar_fn, memmap(), offsets, workers=args.workers)
        view = view_for(bfresh, rows)
        ctx_bar = ot.Context(view, lambda: dict(b), dict(b), seed=1)
        out["tool_barrier_s"], _ = timed(lambda: ot.barrier_rates(ctx_bar, split="validation"))
        edited = {**b, "barrier.0.layers.0.bias": b["barrier.0.layers.0.bias"] + 0.01}
        ctx_edit = ot.Context(view, lambda: dict(edited), dict(b), seed=1)
        out["tool_barrier_edit_s"], _ = timed(
            lambda: ot.barrier_rates(ctx_edit, split="validation")
        )
        out["barrier_over_linear"] = round(out["barrier_warm_s"] / max(out["new_warm_s"], 1e-9), 2)
        out["per_barrier_over_linear"] = round(out["barrier_over_linear"] / args.k, 2)
        out["tool_barrier_edit_over_linear_tool"] = round(
            out["tool_barrier_edit_s"] / max(out["tool_new_s"], 1e-9), 2
        )
    if not args.skip_old:
        old = OldScorer(function, memmap(), offsets)
        out["old_s"], old_scores = timed(lambda: old.score(h, every))
        out["max_abs_diff"] = float(np.abs(old_scores - new_scores).max())
        ctx_old = ot.Context(view_for(old, rows), lambda: dict(h), dict(h), seed=1)
        out["tool_old_s"], _ = timed(lambda: ot.practice_metrics(ctx_old, split="validation"))
    scale = 4_257_928 / args.tokens
    out["scaled_to_incident"] = {
        k: round(v * scale, 2) for k, v in out.items() if k.endswith("_s") and "cached" not in k
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
