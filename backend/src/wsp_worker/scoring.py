"""The worker's own probe scorer: ``linear_probe/v1`` (feature 016; FR-016.18, FR-016.23; FTDD
§6.2, §6.6) and ``mlp_probe/v1`` (feature 034; FTDD §6.4).

The worker imports nothing from ``wsp`` (FTDD §6.1's fence), so the observation tools and program
mode's ``SupportSet`` score rows with this restatement of ``wsp/weight_ops/evaluator.py``: the same
standardisation (a degenerate channel, ``|std| <= 1e-6``, is zeroed, never divided by a floor),
the same six rules and a float32 row score. A unit test pins it to the backend's evaluator, and to
the scorer it replaced (``tests/support/wsp_old_scorer.py``), on every rule at the parity
tolerance (``unit/wsp_worker/test_worker_scoring.py``), so the two cannot drift.

**Vectorised (fix 2026-11-21, run ``wsp_cb092cedad97``).** The scorer it replaced looped in Python
per row, copied every token to float64 and standardised per row: each observation tool took about
three minutes on a 4.26M-token practice set, so a 40-minute session made 18 calls. Now:

- the standardisation is folded into the head once per call, in float64:
  ``(z - mean) / std . w + b = z . w' + (b - mean . w')`` with ``w' = w / std`` and ``w'_j = 0``
  on a degenerate channel (the same zero the old ``np.where`` gave), and likewise for the
  attention query;
- the per-token scores (and the attention logits) are float64 BLAS products over small sub-blocks
  of tokens converted into a reused buffer (``SUB_TOKENS``), over threads when the worker has more
  than one CPU (``workers``), and stored as float32. **float64, not float32**: on the benchmark
  (2026-11-21) the fp16 to float64 copy plus ``dgemv`` ran as fast as the float32 path, while a
  float32 product of a folded head lost up to 1e-4 on scores near 10 when channels carry a large
  mean (cancellation), ten times the bundle's parity tolerance;
- the per-token vector is cached per head digest (:data:`CACHE_ENTRIES`, :data:`CACHE_MAX_BYTES`),
  filled lazily for exactly the rows asked for, so a second tool call on unchanged weights reads
  no activation at all;
- the rules pool those token scores per row from the offsets (``np.add.reduceat``,
  ``np.maximum.reduceat``, a segment softmax); ``rolling_mean_max`` runs :func:`combine` per row
  over the cached float64 values.

**Every activation read goes through :meth:`Scorer.read_rows`** (rows ``first..stop-1`` as a
float32 copy; ``tokens`` is one row of it). Nothing else touches the memory map, so an
instrumented scorer that overrides it records every practice row a tool touches
(``test_observation_tools.py``), and a test that replaces it proves every score flows through it.

**MLP heads (feature 034).** An ``mlp_probe/v1`` head cannot be folded: each pass of tokens is
standardised once (in float64, a degenerate channel zeroed), then the layer chain runs as one
matrix product per layer over the pass (:class:`MlpPrepared`), with the same activations and
LayerNorm as the evaluator (:mod:`wsp_worker.numerics`, one module for both). A pass is one row's
tokens (at most :data:`MLP_SUB_TOKENS` of them, from the row's first), never several rows, so a
row's values are the same bits whichever rows were scored with it. The cache key is
every tensor the head's kind lists (:func:`wsp_worker.kinds.head_tensor_names`), so an edit to
any one layer misses it. The function kinds scored here are the ``SCORER_FAMILIES`` of
:mod:`wsp_worker.kinds`; a dispatch dict (:data:`PREPARE`) picks the head, never a branch on a
kind's name.

**Barrier heads (feature 034-B, FTDD §6.4).** A ``barrier_probe/v1`` head is K MLP sub-barriers
over ONE shared standardisation (:class:`BarrierPrepared`): each block of tokens is standardised
once, each sub-barrier's chain gives ``b_k`` per token, and they compose as the evaluator's
``BarrierHead.compose`` does, in the same order (``(K, n)``, reduced over axis 0, so the sum of an
``lse`` merge adds its terms in the evaluator's order): ``-(1/kappa) * ln sum exp(-kappa (b_k -
delta))`` with the max shift (``lse``, the only merge). A token's score is ``-B`` and its
per-barrier score ``delta - b_k``; both are cached (the per-barrier ones as ``(K, tokens)``), and
a row's score is the max over its tokens (``kinds.ROW_RULES``): :meth:`Scorer.score` answers the
composed ``s``, :meth:`Scorer.barrier_scores` ``s`` and the K ``s_k``. Every bar on such a head is
the structural one (``s > 0``, :mod:`wsp_worker.barrier`), never a re-cut one. Each sub-barrier's
float64 ``b_k`` is cached on its own as well (:meth:`Scorer._sub_entries`, keyed by the shared
standardisation and that sub-barrier's tensors), so a head with one sub-barrier edited computes
only that one (D48; ``bench_wsp_scorer.py --kind barrier_probe``).

Standard library and numpy only. A failure raises :class:`ScoringError`; nothing here reads a file
except ``/sys/fs/cgroup/cpu.max`` (the CPU quota, for the thread count).
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wsp_worker import kinds, numerics

RULES = ("mean", "max", "last", "softmax", "attention", "rolling_mean_max")
EPS = 1e-6
DEFAULT_TAU = 1.0
DEFAULT_WINDOW = 16
#: Rows are scored in blocks of at most this many tokens (one ``read_rows`` call each, and the
#: unit a thread takes): a block is a view of the map, so its size costs no memory.
BLOCK_TOKENS = 65_536
#: Tokens converted to float64 per BLAS call: 64 x 4096 x 8 B = 2 MiB, inside a core's L2
#: (benchmark 2026-11-21: 2.2 GB/s of fp16 a core at 32-64 tokens, 1.5 at 1,024, 1.3 at 4,096).
SUB_TOKENS = 64
#: Tokens per MLP layer-chain pass, at most: a (1,024 x d) float64 block and its hidden
#: activations, small enough to stay in cache-sized pieces (8 MiB at d = 1,024). An MLP or barrier
#: head scores each ROW on its own, in passes of at most this many tokens from the row's first
#: token, so a row's float64 values never depend on the rows scored with it: BLAS rounds a row's
#: product differently with the batch around it (2026-12-28, OpenBLAS 0.3.34: one token alone, and
#: a token beside one or four others, each changed the last bits at some sizes). On the benchmark,
#: rows of 64 to 512 tokens ran at 0.75-0.94x the time of one 1,024-token pass, 16-token rows
#: at 1.37x.
MLP_SUB_TOKENS = 1024
#: Cached heads (a per-token float32 vector, plus the attention logits when the head has a
#: query): 4.26M tokens is 17 MB a vector, so the bound below is far above four entries there.
#: A barrier head's sub-barrier values have their own cache (:meth:`Scorer._sub_entries`):
#: ``CACHE_ENTRIES`` heads' worth of sub-barriers, within its own ``CACHE_MAX_BYTES``.
CACHE_ENTRIES = 4
CACHE_MAX_BYTES = 512 * 1024 * 1024
#: The most threads one scorer starts, whatever the CPU quota says.
MAX_WORKERS = 8
#: The tensors a ``linear_probe/v1`` head is scored with (an MLP head's are every tensor its kind
#: lists: :func:`wsp_worker.kinds.head_tensor_names`).
HEAD_TENSORS = ("weight", "bias", "mean", "std", "attention_query")
CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


class ScoringError(ValueError):
    """The function or tensors cannot be scored (an unknown rule, a missing head)."""


def _vec(tensors: Mapping[str, np.ndarray], name: str) -> np.ndarray | None:
    value = tensors.get(name)
    return None if value is None else np.asarray(value, dtype=np.float64).reshape(-1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    weights: np.ndarray = np.exp(logits - logits.max())
    out: np.ndarray = weights / weights.sum()
    return out


def combine(
    rule: str,
    scores: np.ndarray,
    *,
    attention_logits: np.ndarray | None,
    tau: float,
    window: int,
) -> float:
    if scores.size == 0:
        raise ScoringError("a practice row has no tokens, so it has no score")
    if rule == "mean":
        return float(scores.mean())
    if rule == "max":
        return float(scores.max())
    if rule == "last":
        return float(scores[-1])
    if rule == "softmax":
        if tau <= 0:
            raise ScoringError(f"softmax tau must be > 0, got {tau}")
        return float((_softmax(scores / tau) * scores).sum())
    if rule == "attention":
        if attention_logits is None:
            raise ScoringError("the attention rule needs an 'attention_query' tensor")
        return float((_softmax(attention_logits) * scores).sum())
    if rule == "rolling_mean_max":
        if window < 1:
            raise ScoringError(f"window must be >= 1, got {window}")
        if scores.size <= window:
            return float(scores.mean())
        cumulative = np.concatenate([[0.0], np.cumsum(scores)])
        return float(((cumulative[window:] - cumulative[:-window]) / window).max())
    raise ScoringError(f"unknown rule {rule!r}")


def available_cpus() -> int:
    """The CPUs this process may use: its affinity, capped by the cgroup's quota (a pod's
    ``limits.cpu``), at most :data:`MAX_WORKERS`."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:
        quota, period = CPU_MAX.read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, min(n, MAX_WORKERS))


@dataclass(frozen=True)
class Folded:
    """A head with its standardisation folded in: ``token scores = z @ matrix[:, 0] + offset[0]``
    and, with a query, ``logits = z @ matrix[:, 1] + offset[1]``."""

    matrix: np.ndarray  # float64 (d_model, 1 or 2)
    offset: np.ndarray  # float64 (1 or 2,)

    @property
    def has_query(self) -> bool:
        return int(self.matrix.shape[1]) == 2

    @property
    def sub_tokens(self) -> int:
        return SUB_TOKENS

    @property
    def row_aligned(self) -> bool:
        """Passes run over the block's tokens as they come (a folded head's dot products)."""
        return False

    @property
    def barriers(self) -> int:
        """Sub-barriers (none: one score per token)."""
        return 0

    def apply(self, z: np.ndarray) -> np.ndarray:
        """``(n, d)`` float64 raw activations to ``(n, 1 or 2)``: scores (and logits)."""
        out: np.ndarray = z @ self.matrix + self.offset  # one BLAS call: scores and logits
        return out


def _prepare_linear(
    tensors: Mapping[str, np.ndarray], block: Mapping[str, Any], d_model: int
) -> Folded:
    weight = _vec(tensors, "weight")
    if weight is not None and weight.size != d_model:
        raise ScoringError(f"activations are d_model={d_model}, the head {weight.size}")
    return fold(tensors)


def _standardiser(
    tensors: Mapping[str, np.ndarray], d_model: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """``(shift, scale)`` with ``z' = (z - shift) * scale``; a degenerate channel's scale is 0
    (``LinearHead.standardise``)."""
    mean, std = _vec(tensors, "mean"), _vec(tensors, "std")
    for name, v in (("mean", mean), ("std", std)):
        if v is not None and v.size != d_model:
            raise ScoringError(f"activations are d_model={d_model}, '{name}' has {v.size}")
    scale = None
    if std is not None:
        degenerate = np.abs(std) <= EPS
        scale = np.where(degenerate, 0.0, 1.0 / np.where(degenerate, 1.0, std))
    return mean, scale


@dataclass(frozen=True)
class MlpPrepared:
    """An ``mlp_probe/v1`` head ready to score blocks of tokens (FTDD §6.4): standardise, then
    ``a_i = act(norm_i(a_{i-1} W_i^T + b_i))`` and ``logit = a W_{L-1}^T + b_{L-1}``; with a
    query, the attention logit ``z' . q``. float64 throughout."""

    shift: np.ndarray | None
    scale: np.ndarray | None
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    norms: tuple[tuple[np.ndarray, np.ndarray], ...] | None
    norm_eps: float
    activation: str
    query: np.ndarray | None

    @property
    def has_query(self) -> bool:
        return self.query is not None

    @property
    def sub_tokens(self) -> int:
        return MLP_SUB_TOKENS

    @property
    def row_aligned(self) -> bool:
        """Each row is scored on its own (:data:`MLP_SUB_TOKENS`)."""
        return True

    @property
    def hidden_layers(self) -> int:
        return len(self.layers) - 1

    def standardise(self, z: np.ndarray) -> np.ndarray:
        if self.shift is not None:
            z = z - self.shift
        if self.scale is not None:
            z = z * self.scale
        return z

    def _chain(self, z: np.ndarray, depth: int) -> np.ndarray:
        """Standardised ``z`` through the first ``depth`` hidden layers."""
        act = numerics.ACTIVATIONS[self.activation]
        a = z
        for i, (w, b) in enumerate(self.layers[:depth]):
            pre = a @ w.T + b
            if self.norms is not None:
                gamma, beta = self.norms[i]
                pre = numerics.layer_norm(pre, gamma, beta, self.norm_eps)
            a = act(pre)
        return a

    @property
    def barriers(self) -> int:
        """Sub-barriers (none: one logit per token)."""
        return 0

    def hidden(self, z: np.ndarray, layer: int) -> np.ndarray:
        """``(n, d)`` raw activations to hidden layer ``layer``'s unit activations (after its
        norm and activation): ``(n, w_layer)``."""
        return self._chain(self.standardise(z), int(layer) + 1)

    def logits(self, standard: np.ndarray) -> np.ndarray:
        """``(n, d)`` STANDARDISED activations to the ``(n, 1)`` output logits."""
        w, b = self.layers[-1]
        out: np.ndarray = self._chain(standard, self.hidden_layers) @ w.T + b
        return out

    def apply(self, z: np.ndarray) -> np.ndarray:
        """``(n, d)`` raw activations to ``(n, 1 or 2)``: logits (and attention logits)."""
        z = self.standardise(z)
        logit = self.logits(z)
        if self.query is None:
            return logit
        out: np.ndarray = np.concatenate([logit, (z @ self.query)[:, None]], axis=1)
        return out

    def unit_head(self, barrier: int | None) -> MlpPrepared:
        """The head whose hidden units the unit tools read: this one (an MLP has no
        sub-barriers, so ``barrier`` must be ``None``)."""
        if barrier is not None:
            raise ScoringError("an mlp_probe head has no sub-barriers: leave 'barrier' out")
        return self


def _mlp_stack(
    tensors: Mapping[str, np.ndarray], block: Mapping[str, Any], d_model: int, prefix: str = ""
) -> tuple[
    tuple[tuple[np.ndarray, np.ndarray], ...],
    tuple[tuple[np.ndarray, np.ndarray], ...] | None,
    float,
    str,
]:
    """One MLP's layers, norms, ``norm_eps`` and activation, its tensors named ``prefix`` +
    ``layers.{i}.…`` (``""`` for an ``mlp_probe`` head, ``barrier.{k}.`` for a sub-barrier)."""
    activation = str(block.get("activation"))
    if activation not in numerics.ACTIVATIONS:
        raise ScoringError(
            f"unknown activation {activation!r}; known: {', '.join(numerics.ACTIVATIONS)}"
        )
    depth = len(block.get("widths") or []) + 1
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    previous = d_model
    for i in range(depth):
        name = f"{prefix}layers.{i}"
        w, b = tensors.get(f"{name}.weight"), tensors.get(f"{name}.bias")
        if w is None or b is None:
            raise ScoringError(f"the head needs '{name}.weight' and its bias")
        w64 = np.asarray(w, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        if w64.ndim != 2 or w64.shape[1] != previous or b64.size != w64.shape[0]:
            raise ScoringError(
                f"'{name}.weight' is {list(w64.shape)} with a bias of {b64.size}; the layer "
                f"takes {previous} inputs (activations are d_model={d_model})"
            )
        layers.append((w64, b64))
        previous = int(w64.shape[0])
    if previous != 1:
        raise ScoringError(
            f"the output layer {prefix}layers.{depth - 1} has {previous} units, not 1"
        )
    norms = None
    if block.get("norm") == "layernorm":
        pairs = []
        for i in range(depth - 1):
            name = f"{prefix}layers.{i}.norm"
            g, be = _vec(tensors, f"{name}.weight"), _vec(tensors, f"{name}.bias")
            if g is None or be is None:
                raise ScoringError(f"norm layernorm needs '{name}.weight' and .bias")
            pairs.append((g, be))
        norms = tuple(pairs)
    eps = block.get("norm_eps")
    return tuple(layers), norms, 1e-5 if eps is None else float(eps), activation


def _prepare_mlp(
    tensors: Mapping[str, np.ndarray], block: Mapping[str, Any], d_model: int
) -> MlpPrepared:
    layers, norms, eps, activation = _mlp_stack(tensors, block, d_model)
    shift, scale = _standardiser(tensors, d_model)
    query = _vec(tensors, "attention_query")
    if query is not None:
        if query.size != d_model:
            raise ScoringError(f"'attention_query' has {query.size} entries, d_model={d_model}")
        query = query.reshape(-1, 1)[:, 0]
    return MlpPrepared(shift, scale, layers, norms, eps, activation, query)


#: The composition rules of a barrier head (``wsp.weight_ops.evaluator.MERGES``).
#: ``lse`` only: D50b (operator, 2026-12-28; review 034-B) narrowed ``min`` away (no producer).
MERGES = ("lse",)


@dataclass(frozen=True)
class BarrierPrepared:
    """A ``barrier_probe/v1`` head ready to score blocks of tokens (034-B, FTDD §6.4): K
    sub-barriers (:class:`MlpPrepared`, each holding the ONE shared standardisation, no query)
    composed by ``merge``. float64 throughout; :meth:`apply` answers ``(n, 1 + K)``: the token
    score ``-B``, then each sub-barrier's ``delta - b_k``."""

    shift: np.ndarray | None
    scale: np.ndarray | None
    subs: tuple[MlpPrepared, ...]
    kappa: float
    delta: float
    merge: str

    @property
    def has_query(self) -> bool:
        return False

    @property
    def sub_tokens(self) -> int:
        return MLP_SUB_TOKENS

    @property
    def row_aligned(self) -> bool:
        """Each row is scored on its own (:data:`MLP_SUB_TOKENS`)."""
        return True

    @property
    def barriers(self) -> int:
        return len(self.subs)

    def standardise(self, z: np.ndarray) -> np.ndarray:
        if self.shift is not None:
            z = z - self.shift
        if self.scale is not None:
            z = z * self.scale
        return z

    def compose(self, b: np.ndarray) -> np.ndarray:
        """``(K, n)`` sub-barrier values to ``(n,)`` composed B: the evaluator's
        ``BarrierHead.compose``, operation for operation."""
        x = -self.kappa * (b - self.delta)
        m = x.max(axis=0)
        out: np.ndarray = -(m + np.log(np.exp(x - m).sum(axis=0))) / self.kappa
        return out

    def apply_known(
        self, z: np.ndarray, known: Sequence[np.ndarray | None]
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(n, d)`` raw activations to ``(n, 1 + K)`` (``-B``, then ``delta - b_k``) and the
        ``(K, n)`` sub-barrier values ``b_k`` (the evaluator's ``BarrierHead.per_barrier``
        layout). ``known[k]``, when given, is sub-barrier ``k``'s float64 ``b_k`` for these tokens
        from the scorer's sub-barrier cache, computed as here: only the others run (and ``z`` is
        standardised only when one does)."""
        standard: np.ndarray | None = None
        values: list[np.ndarray] = []
        for sub, cached in zip(self.subs, known, strict=True):
            if cached is None:
                if standard is None:
                    standard = self.standardise(z)
                cached = sub.logits(standard).reshape(-1)
            values.append(cached)
        b = np.stack(values)
        out: np.ndarray = np.concatenate([-self.compose(b)[None, :], self.delta - b]).T
        return out, b

    def apply(self, z: np.ndarray) -> np.ndarray:
        """``(n, d)`` raw activations to ``(n, 1 + K)``: ``-B``, then ``delta - b_k``."""
        return self.apply_known(z, [None] * self.barriers)[0]

    def unit_head(self, barrier: int | None) -> MlpPrepared:
        """Sub-barrier ``barrier``'s MLP (with the shared standardisation), whose hidden units the
        unit tools read; a barrier head needs the index."""
        if barrier is None:
            raise ScoringError(
                f"a barrier_probe head has {self.barriers} sub-barriers: name one with "
                f"'barrier' (0..{self.barriers - 1})"
            )
        if isinstance(barrier, bool) or not isinstance(barrier, int):
            raise ScoringError("'barrier' must be an integer index")
        if not 0 <= barrier < self.barriers:
            raise ScoringError(f"'barrier' must be in 0..{self.barriers - 1}, got {barrier}")
        return self.subs[barrier]


#: A sub-barrier's tensor names start ``barrier.{k}.`` (``kinds.ROLES``); every other tensor of a
#: barrier head (the shared standardisation) starts otherwise.
SUB_PREFIX = "barrier.{k}."
SUB_ROOT = "barrier."


def _prepare_barrier(
    tensors: Mapping[str, np.ndarray], block: Mapping[str, Any], d_model: int
) -> BarrierPrepared:
    k_count = len(block.get("barriers") or [])
    if k_count < 1:
        raise ScoringError("a barrier_probe head needs at least one barrier")
    kappa, delta = float(block.get("kappa", 0.0)), float(block.get("delta", 0.0))
    if not (math.isfinite(kappa) and kappa > 0) or not math.isfinite(delta):
        raise ScoringError(f"a barrier head needs a finite kappa > 0 and a finite delta ({kappa})")
    merge = str(block.get("merge", "lse"))
    if merge not in MERGES:
        raise ScoringError(f"unknown barrier merge {merge!r}; known: {', '.join(MERGES)}")
    shift, scale = _standardiser(tensors, d_model)
    subs = []
    for k in range(k_count):
        layers, norms, eps, activation = _mlp_stack(tensors, block, d_model, SUB_PREFIX.format(k=k))
        subs.append(MlpPrepared(shift, scale, layers, norms, eps, activation, None))
    return BarrierPrepared(shift, scale, tuple(subs), kappa, delta, merge)


#: Scorer family -> its head builder (034 IC-1: a dispatch dict keyed by the kind table's
#: families, never a branch on a kind's name). Its keys are ``kinds.SCORER_FAMILIES``.
PREPARE: dict[str, Any] = {
    "linear": _prepare_linear,
    "mlp": _prepare_mlp,
    "barrier": _prepare_barrier,
}
assert set(PREPARE) == set(kinds.SCORER_FAMILIES), "PREPARE must cover kinds.SCORER_FAMILIES"


def fold(tensors: Mapping[str, np.ndarray]) -> Folded:
    """``(z - mean) / std . v = z . (v / std) - mean . (v / std)``, a degenerate channel's term
    zero exactly as the per-row ``np.where`` made it, for the weight and the attention query."""
    weight, bias = _vec(tensors, "weight"), _vec(tensors, "bias")
    if weight is None or bias is None or bias.size != 1:
        raise ScoringError("a linear probe needs a 1-D 'weight' and a [1] 'bias' tensor")
    mean, std, query = _vec(tensors, "mean"), _vec(tensors, "std"), _vec(tensors, "attention_query")
    for name, v in (("mean", mean), ("std", std), ("attention_query", query)):
        if v is not None and v.size != weight.size:
            raise ScoringError(f"'{name}' has {v.size} entries but 'weight' has {weight.size}")
    columns = [weight] if query is None else [weight, query]
    if std is not None:
        degenerate = np.abs(std) <= EPS
        scale = np.where(degenerate, 0.0, 1.0 / np.where(degenerate, 1.0, std))
        columns = [c * scale for c in columns]
    offsets = [float(bias[0]), 0.0][: len(columns)]
    if mean is not None:
        offsets = [o - float(mean @ c) for o, c in zip(offsets, columns, strict=True)]
    matrix = np.ascontiguousarray(np.stack(columns, axis=1), dtype=np.float64)
    return Folded(matrix, np.asarray(offsets, dtype=np.float64))


def head_digest(tensors: Mapping[str, np.ndarray], names: Sequence[str] = HEAD_TENSORS) -> str:
    """The cache key: every tensor the scorer reads (``names``), by name, shape and float64
    bits."""
    h = hashlib.sha256()
    for name in names:
        v = tensors.get(name)
        if v is None:
            h.update(f"{name}:absent;".encode())
            continue
        a = np.ascontiguousarray(np.asarray(v, dtype=np.float64))
        h.update(f"{name}:{a.shape};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass
class _Entry:
    """One head's per-token scores (and logits, or a barrier head's ``(K, tokens)`` per-barrier
    scores), valid for the rows marked ``done``. One spare slot at the end, so ``reduceat`` may
    index a row that ends at the last token."""

    scores: np.ndarray
    logits: np.ndarray | None
    done: np.ndarray
    per_barrier: np.ndarray | None = None

    @property
    def nbytes(self) -> int:
        return int(
            self.scores.nbytes
            + (0 if self.logits is None else self.logits.nbytes)
            + (0 if self.per_barrier is None else self.per_barrier.nbytes)
            + self.done.nbytes
        )


@dataclass
class _SubEntry:
    """One sub-barrier's float64 ``b_k`` per token (its MLP over the shared standardisation),
    valid for the rows marked ``done``, with the same spare slot as :class:`_Entry`."""

    values: np.ndarray
    done: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes + self.done.nbytes)


class Scorer:
    """Row scores for one function over the practice activations, for any set of head tensors."""

    def __init__(
        self,
        function: Mapping[str, Any],
        activations: np.ndarray,
        offsets: np.ndarray,
        *,
        workers: int | None = None,
    ) -> None:
        family = kinds.family(function)
        if family not in kinds.SCORER_FAMILIES:
            raise ScoringError(f"function kind {function.get('kind')!r} is not scored here")
        self._function = dict(function)
        spec = kinds.block(function)
        self._spec = spec
        self._prepare = PREPARE[str(family)]
        params = spec.get("params") or {}
        #: The pooling rule: the probe's own, or the family's fixed one (a barrier: max).
        self.rule = str(spec.get("rule") or kinds.ROW_RULES.get(str(family), ""))
        #: Every bar on this head is the structural one (a barrier): no tool may re-cut one.
        self.structural = kinds.is_structural(function)
        self.tau = DEFAULT_TAU if params.get("tau") is None else float(params["tau"])
        self.window = DEFAULT_WINDOW if params.get("window") is None else int(params["window"])
        self._activations = activations
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.d_model = int(activations.shape[-1])
        self.workers = available_cpus() if workers is None else max(1, int(workers))
        self._cache: OrderedDict[str, _Entry] = OrderedDict()
        self._subs: OrderedDict[str, _SubEntry] = OrderedDict()

    @property
    def rows(self) -> int:
        return int(self.offsets.size) - 1

    @property
    def function(self) -> dict[str, Any]:
        """The function this scorer scores (a copy)."""
        return dict(self._function)

    # --------------------------------------------------------------------- the one read

    def read_rows(self, first: int, stop: int) -> np.ndarray:
        """Rows ``first..stop-1``'s token activations, as a read-only view of the map (pages are
        read as the scorer converts them). THE ONLY READ of the activations: every other method
        comes through here, and only :meth:`tokens` hands values out, as a copy."""
        if not 0 <= first < stop <= self.rows:
            raise ScoringError(
                f"rows {first}..{stop - 1} are outside the {self.rows} practice rows"
            )
        start, end = int(self.offsets[first]), int(self.offsets[stop])
        view: np.ndarray = self._activations[start:end]
        return view

    def tokens(self, row: int) -> np.ndarray:
        """One row's token activations, as float64 (a copy: the caller cannot reach the memmap)."""
        if not 0 <= row < self.rows:
            raise ScoringError(f"row {row} is outside the {self.rows} practice rows")
        return np.array(self.read_rows(int(row), int(row) + 1), dtype=np.float64)

    # --------------------------------------------------------------------- token scores

    def _entry(self, tensors: Mapping[str, np.ndarray], rows: np.ndarray) -> _Entry:
        """The cached token scores for this head, computed for any of ``rows`` not yet done."""
        names = kinds.head_tensor_names(self._function, tensors)
        key = head_digest(tensors, names)
        entry = self._cache.get(key)
        folded: Any = None
        if entry is None:
            folded = self._prepare(tensors, self._spec, self.d_model)
            tokens = int(self.offsets[-1])
            k = int(folded.barriers)
            entry = _Entry(
                np.zeros(tokens + 1, dtype=np.float32),
                np.zeros(tokens + 1, dtype=np.float32) if folded.has_query else None,
                np.zeros(self.rows, dtype=bool),
                np.zeros((k, tokens + 1), dtype=np.float32) if k else None,
            )
            self._cache[key] = entry
            self._evict()
        else:
            self._cache.move_to_end(key)
        missing = np.unique(rows[~entry.done[rows]])
        if missing.size:
            if folded is None:
                folded = self._prepare(tensors, self._spec, self.d_model)
            count = int(folded.barriers)
            subs = self._sub_entries(tensors, names, count) if count else None
            self._fill(entry, folded, missing, subs)
        return entry

    def _sub_entries(
        self, tensors: Mapping[str, np.ndarray], names: Sequence[str], count: int
    ) -> list[_SubEntry]:
        """Each sub-barrier's cached ``b_k`` (034-B, D48), keyed by the shared standardisation
        and that sub-barrier's own tensors: a head with ONE sub-barrier edited (the editor's
        loop; only sub-barrier tensors are editable) recomputes that one and reads the other
        K - 1 here. Rows are scored on their own (:data:`MLP_SUB_TOKENS`), so a cached value is
        bit for bit the value a fresh scorer computes. The least recently used go first, past
        ``CACHE_ENTRIES`` heads' worth or ``CACHE_MAX_BYTES``, never one this head uses."""
        shared = [n for n in names if not n.startswith(SUB_ROOT)]
        tokens = int(self.offsets[-1])
        out: list[_SubEntry] = []
        for k in range(count):
            prefix = SUB_PREFIX.format(k=k)
            own = [n for n in names if n.startswith(prefix)]
            key = f"{k}:{head_digest(tensors, [*shared, *own])}"
            sub = self._subs.get(key)
            if sub is None:
                sub = _SubEntry(
                    np.zeros(tokens + 1, dtype=np.float64), np.zeros(self.rows, dtype=bool)
                )
                self._subs[key] = sub
            else:
                self._subs.move_to_end(key)
            out.append(sub)
        # This head's entries are the most recent ``count``: popping from the front never
        # reaches one while more than ``count`` remain.
        while len(self._subs) > count and (
            len(self._subs) > CACHE_ENTRIES * count
            or sum(e.nbytes for e in self._subs.values()) > CACHE_MAX_BYTES
        ):
            self._subs.popitem(last=False)
        return out

    def _evict(self) -> None:
        while len(self._cache) > 1 and (
            len(self._cache) > CACHE_ENTRIES
            or sum(e.nbytes for e in self._cache.values()) > CACHE_MAX_BYTES
        ):
            self._cache.popitem(last=False)

    def _blocks(self, missing: np.ndarray) -> list[tuple[int, int]]:
        """``missing`` (sorted, unique) as runs of consecutive rows, each cut into blocks of at
        most ``BLOCK_TOKENS`` tokens (a row longer than that is a block of its own)."""
        budget = BLOCK_TOKENS
        breaks = np.flatnonzero(np.diff(missing) != 1) + 1
        blocks: list[tuple[int, int]] = []
        for run in np.split(missing, breaks):
            first, stop = int(run[0]), int(run[-1]) + 1
            while first < stop:
                limit = int(self.offsets[first]) + budget
                cut = int(np.searchsorted(self.offsets, limit, side="right")) - 1
                cut = min(max(cut, first + 1), stop)
                blocks.append((first, cut))
                first = cut
        return blocks

    def _passes(self, first: int, stop: int, sub: int, aligned: bool) -> list[tuple[int, int, int]]:
        """Block ``first..stop-1``'s passes as ``(row, at, end)`` token ranges from the block's
        first token: runs of ``sub`` tokens across the block, or, ``aligned``, each row's own
        tokens in runs of ``sub`` from its first (``row`` is -1 for a pass across rows)."""
        start = int(self.offsets[first])
        if not aligned:
            total = int(self.offsets[stop]) - start
            return [(-1, at, min(at + sub, total)) for at in range(0, total, sub)]
        passes: list[tuple[int, int, int]] = []
        for row in range(first, stop):
            begin, end = int(self.offsets[row]) - start, int(self.offsets[row + 1]) - start
            passes.extend((row, at, min(at + sub, end)) for at in range(begin, end, sub))
        return passes

    def _fill(
        self,
        entry: _Entry,
        folded: Any,
        missing: np.ndarray,
        subs: list[_SubEntry] | None = None,
    ) -> None:
        """Token scores for ``missing`` rows by ``folded`` (a :class:`Folded`, an
        :class:`MlpPrepared` or a :class:`BarrierPrepared`), read ONLY through
        :meth:`read_rows`; a barrier head reads each sub-barrier's ``b_k`` from ``subs`` for a
        row it is done for, and stores the ones it computes."""
        sub = int(folded.sub_tokens)
        aligned = bool(folded.row_aligned)
        assert subs is None or aligned, "a sub-barrier cache is kept per row: passes are rows"

        def one(block: tuple[int, int]) -> None:
            first, stop = block
            z = self.read_rows(first, stop)
            start = int(self.offsets[first])
            buffer = np.empty((min(sub, z.shape[0]), self.d_model), dtype=np.float64)
            for row, at, end in self._passes(first, stop, sub, aligned):
                n = end - at
                np.copyto(buffer[:n], z[at:end])
                lo, hi = start + at, start + end
                if subs is None:
                    out = folded.apply(buffer[:n])
                else:
                    known = [c.values[lo:hi] if c.done[row] else None for c in subs]
                    out, b = folded.apply_known(buffer[:n], known)
                    for c, cached, values in zip(subs, known, b, strict=True):
                        if cached is None:
                            c.values[lo:hi] = values
                entry.scores[lo:hi] = out[:, 0]
                if entry.logits is not None:
                    entry.logits[lo:hi] = out[:, 1]
                if entry.per_barrier is not None:
                    entry.per_barrier[:, lo:hi] = out[:, 1:].T

        blocks = self._blocks(missing)
        if self.workers > 1 and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=min(self.workers, len(blocks))) as pool:
                list(pool.map(one, blocks))
        else:
            for block in blocks:
                one(block)
        entry.done[missing] = True
        for c in subs or ():
            c.done[missing] = True

    def hidden_tokens(
        self,
        tensors: Mapping[str, np.ndarray],
        layer: int,
        rows: Sequence[int] | np.ndarray,
        barrier: int | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """An MLP head's (or sub-barrier ``barrier``'s) hidden layer ``layer`` over ``rows``'
        tokens, in pieces: each a pair ``(row of each token, (n, w_layer) unit activations)``.
        Read through :meth:`read_rows` only, never cached (the observation tools' unit
        summaries, FTDD §6.9)."""
        head = self.mlp_layers(tensors, barrier)
        if not 0 <= int(layer) < head.hidden_layers:
            raise ScoringError(f"layer must be a hidden layer, 0..{head.hidden_layers - 1}")
        chosen = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1))
        if chosen.size == 0:
            return
        if chosen[0] < 0 or chosen[-1] >= self.rows:
            raise ScoringError(f"a row is outside the {self.rows} practice rows")
        for first, stop in self._blocks(chosen):
            z = self.read_rows(first, stop)
            lengths = np.diff(self.offsets[first : stop + 1])
            owner = np.repeat(np.arange(first, stop, dtype=np.int64), lengths)
            for at in range(0, z.shape[0], MLP_SUB_TOKENS):
                part = np.asarray(z[at : at + MLP_SUB_TOKENS], dtype=np.float64)
                yield owner[at : at + part.shape[0]], head.hidden(part, int(layer))

    def mlp_layers(
        self, tensors: Mapping[str, np.ndarray], barrier: int | None = None
    ) -> MlpPrepared:
        """The MLP whose hidden units the unit tools read, as the scorer reads it (weights only;
        no activation is read): an ``mlp_probe`` head itself, or a barrier head's sub-barrier
        ``barrier`` (required there, refused on an MLP)."""
        head = self._prepare(tensors, self._spec, self.d_model)
        unit_head = getattr(head, "unit_head", None)
        if unit_head is None:
            raise ScoringError("only an mlp_probe or barrier_probe head has hidden units")
        chosen: MlpPrepared = unit_head(barrier)
        return chosen

    def token_scores(self, tensors: Mapping[str, np.ndarray], row: int) -> np.ndarray:
        """One row's per-token scores, as float64."""
        if not 0 <= row < self.rows:
            raise ScoringError(f"row {row} is outside the {self.rows} practice rows")
        entry = self._entry(tensors, np.asarray([row], dtype=np.int64))
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        return entry.scores[start:end].astype(np.float64)

    # --------------------------------------------------------------------- row scores

    def score(
        self, tensors: Mapping[str, np.ndarray], rows: Sequence[int] | np.ndarray
    ) -> np.ndarray:
        """float32 row scores for ``rows`` (any order, repeats allowed)."""
        return self._scored(tensors, rows)[0]

    def _scored(
        self, tensors: Mapping[str, np.ndarray], rows: Sequence[int] | np.ndarray
    ) -> tuple[np.ndarray, _Entry | None]:
        """:meth:`score`'s float32 row scores and the cache entry they were pooled from (``None``
        for no rows): ONE :func:`head_digest` of the head, which :meth:`barrier_scores` reuses
        for its per-barrier scores instead of keying the cache a second time (034-B debt)."""
        chosen = np.asarray(rows, dtype=np.int64).reshape(-1)
        if chosen.size == 0:
            return np.empty(0, dtype=np.float32), None
        if chosen.min() < 0 or chosen.max() >= self.rows:
            bad = int(chosen[(chosen < 0) | (chosen >= self.rows)][0])
            raise ScoringError(f"row {bad} is outside the {self.rows} practice rows")
        if self.rule not in RULES:
            raise ScoringError(f"unknown rule {self.rule!r}")
        starts, ends = self.offsets[chosen], self.offsets[chosen + 1]
        lengths = ends - starts
        if (lengths <= 0).any():
            raise ScoringError("a practice row has no tokens, so it has no score")
        if self.rule == "attention" and _vec(tensors, "attention_query") is None:
            raise ScoringError("the attention rule needs an 'attention_query' tensor")
        entry = self._entry(tensors, chosen)
        pooled = pool(
            self.rule, entry.scores, entry.logits, starts, ends, tau=self.tau, window=self.window
        )
        return pooled.astype(np.float32), entry

    def barrier_scores(
        self, tensors: Mapping[str, np.ndarray], rows: Sequence[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """A barrier head's float32 row scores ``s`` (``(n,)``, the max over each row's tokens of
        ``-B``) and per-barrier scores ``s_k`` (``(K, n)``, the max of ``delta - b_k``), for
        ``rows`` (any order, repeats allowed): the evaluator's ``barrier_row_scores``. The head
        is digested once (:meth:`_scored`): ``s`` and ``s_k`` come from the same cache entry."""
        if not self.structural:
            raise ScoringError("only a barrier_probe head has per-barrier scores")
        chosen = np.asarray(rows, dtype=np.int64).reshape(-1)
        s, entry = self._scored(tensors, chosen)  # validates the rows and fills the cache
        if entry is None:
            return s, np.empty((kinds.barrier_count(self._function), 0), dtype=np.float32)
        assert entry.per_barrier is not None
        starts, ends = self.offsets[chosen], self.offsets[chosen + 1]
        s_k = np.stack(
            [
                pool("max", per, None, starts, ends, tau=self.tau, window=self.window)
                for per in entry.per_barrier
            ]
        )
        return s, s_k.astype(np.float32)


def pool(
    rule: str,
    scores: np.ndarray,
    logits: np.ndarray | None,
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    tau: float,
    window: int,
) -> np.ndarray:
    """Each row ``[starts[i], ends[i])``'s score under ``rule``, in float64. ``scores`` has a spare
    slot after its last token, so an ``ends`` equal to the token count is a valid index."""
    lengths = (ends - starts).astype(np.float64)
    pairs = np.empty(2 * starts.size, dtype=np.intp)
    pairs[0::2], pairs[1::2] = starts, ends
    if rule == "mean":
        out: np.ndarray = np.add.reduceat(scores, pairs, dtype=np.float64)[0::2] / lengths
        return out
    if rule == "max":
        return np.maximum.reduceat(scores, pairs)[0::2].astype(np.float64)
    if rule == "last":
        last: np.ndarray = scores[ends - 1].astype(np.float64)
        return last
    if rule == "rolling_mean_max":
        if window < 1:
            raise ScoringError(f"window must be >= 1, got {window}")
        return np.fromiter(
            (
                combine(
                    rule,
                    scores[s:e].astype(np.float64),
                    attention_logits=None,
                    tau=tau,
                    window=window,
                )
                for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
            ),
            dtype=np.float64,
            count=starts.size,
        )
    # softmax and attention: a segment softmax over the rows' tokens, gathered contiguously.
    if rule == "softmax" and tau <= 0:
        raise ScoringError(f"softmax tau must be > 0, got {tau}")
    if rule == "attention" and logits is None:
        raise ScoringError("the attention rule needs an 'attention_query' tensor")
    counts = (ends - starts).astype(np.int64)
    local = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.intp)
    gather = np.repeat(starts - local, counts) + np.arange(int(counts.sum()))
    values = scores[gather].astype(np.float64)
    if rule == "softmax":
        weights_from = values / tau
    else:
        assert logits is not None
        weights_from = logits[gather].astype(np.float64)
    row_of = np.repeat(np.arange(starts.size), counts)
    peak = np.maximum.reduceat(weights_from, local)
    e = np.exp(weights_from - peak[row_of])
    result: np.ndarray = np.add.reduceat(e * values, local) / np.add.reduceat(e, local)
    return result


# ----------------------------------------------------------------------------- metrics


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Mann-Whitney AUROC with ties counted half; ``None`` with only one class present."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (pos.size * neg.size))


def bar_at(scores: np.ndarray, labels: np.ndarray, target_fpr: float) -> float | None:
    """The practice-cut bar: the lowest threshold whose false-alarm rate on the negatives is at
    most ``target_fpr`` (a row fires when its score is strictly above the bar)."""
    neg = np.sort(np.asarray(scores, dtype=np.float64)[~np.asarray(labels).astype(bool)])
    if neg.size == 0:
        return None
    allowed = int(np.floor(target_fpr * neg.size))
    return float(neg[neg.size - 1 - allowed]) if allowed < neg.size else float(neg[0]) - 1.0


def rates(scores: np.ndarray, labels: np.ndarray, bar: float | None) -> dict[str, float | None]:
    """Recall and false-alarm rate of ``score > bar``."""
    if bar is None:
        return {"recall": None, "false_alarm_rate": None}
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    fired = s > bar
    return {
        "recall": None if not y.any() else float(fired[y].mean()),
        "false_alarm_rate": None if y.all() else float(fired[~y].mean()),
    }


def cut_bar(negative_scores: np.ndarray, target_fpr: float) -> float | None:
    """The bar the held-out verdict cuts for EVERY head: miWorkbench's ``calibrate``
    (``services/probe_monitor_trainer.py``), restated. From negatives alone: ``allowed =
    int(target_fpr * n)`` false alarms (rounded down), the bar is the ``allowed``-th highest
    negative score and a row fires at ``score >= bar``; ``None`` (fire on nothing) when the budget
    allows none. ``None`` too with no negatives, where miWorkbench refuses to cut one."""
    s = np.sort(np.asarray(negative_scores, dtype=np.float64).reshape(-1))[::-1]
    allowed = int(target_fpr * s.size)
    if s.size == 0 or allowed <= 0:
        return None
    return float(s[allowed - 1])


def rates_at_or_above(
    scores: np.ndarray, labels: np.ndarray, bar: float | None
) -> dict[str, float | int | None]:
    """Recall, false-alarm rate and their counts of ``score >= bar`` (the verdict's rule;
    ``evaluate.metrics_disagree``); a ``None`` bar fires on nothing."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    fired = np.zeros(s.size, dtype=bool) if bar is None else s >= bar
    positives, negatives = int(y.sum()), int((~y).sum())
    false_alarms = int(fired[~y].sum())
    return {
        "recall": None if not positives else float(fired[y].sum()) / positives,
        "false_alarm_rate": None if not negatives else false_alarms / negatives,
        "false_alarms": false_alarms,
        "positives": positives,
        "negatives": negatives,
    }
