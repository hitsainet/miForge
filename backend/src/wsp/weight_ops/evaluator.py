"""The function evaluator: ``linear_probe/v1`` (FR-016.2; FTDD §6.2).

miForge re-implements the bundle's function so that it can **check** the bundle rather than trust
it:
a bundle is accepted only if this evaluator reproduces the owner's ``function.parity`` scores within
the
tolerance (the pilot's B1 discipline). The definition is miWorkbench's
(``backend/src/ml/probe_monitor_model.py``), restated in numpy:

- ``score_t = w · standardise(z_t) + b``, where ``standardise`` subtracts ``mean`` and divides by
  ``std``,
  and a **degenerate channel** (``|std| <= eps``, eps = 1e-6) is **zeroed**, never divided by a
  floor
  (miWorkbench's ``ProbeHead.standardise``: clamping amplified a dead channel 1000x);
- one of the six rules combines the per-token scores of a row: ``mean``, ``max``, ``last``,
  ``softmax``
  (``tau``), ``attention`` (weights ``softmax(q · standardise(z_t))``, values ``score_t``), and
  ``rolling_mean_max`` (``window``; a row no longer than the window is its mean).

The practice rows hold exactly the tokens the owner scored (scope and template prefix are applied at
capture, 044 FTDD §4.5), so a row's tokens are ``activations[offsets[r]:offsets[r+1]]``.

Arithmetic is float64 and the row score is rounded to float32, the owner's score dtype. ``sae/v1``
is
phase 4 and refused here until then (PF-19).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

import wsp_worker.numerics as numerics
from core.errors import refuse
from wsp.weight_ops.tensor import Tensor

RULES = ("mean", "max", "last", "softmax", "attention", "rolling_mean_max")
EPS = 1e-6
DEFAULT_TAU = 1.0
DEFAULT_WINDOW = 16


@dataclass(frozen=True)
class LinearHead:
    weight: np.ndarray
    bias: float
    mean: np.ndarray | None
    std: np.ndarray | None
    attention_query: np.ndarray | None

    @classmethod
    def from_tensors(cls, tensors: dict[str, Tensor]) -> LinearHead:
        def vec(name: str) -> np.ndarray | None:
            t = tensors.get(name)
            return None if t is None else t.values64().reshape(-1)

        weight = vec("weight")
        bias = vec("bias")
        if weight is None or bias is None or bias.size != 1:
            raise refuse(
                "wsp_bundle_invalid",
                "A linear_probe bundle needs a 1-D 'weight' and a [1] 'bias' tensor.",
            )
        head = cls(weight, float(bias[0]), vec("mean"), vec("std"), vec("attention_query"))
        for name in ("mean", "std", "attention_query"):
            v = getattr(head, name)
            if v is not None and v.shape != weight.shape:
                raise refuse(
                    "wsp_bundle_invalid",
                    f"Tensor '{name}' has {v.size} entries but 'weight' has {weight.size}.",
                )
        return head

    def standardise(self, z: np.ndarray) -> np.ndarray:
        out = z
        if self.mean is not None:
            out = out - self.mean
        if self.std is not None:
            degenerate = np.abs(self.std) <= EPS
            divisor = np.where(degenerate, 1.0, self.std)
            out = np.where(degenerate, 0.0, out / divisor)
        return out


def combine(
    rule: str,
    scores: np.ndarray,
    *,
    attention_logits: np.ndarray | None = None,
    tau: float = DEFAULT_TAU,
    window: int = DEFAULT_WINDOW,
) -> float:
    """Combine one row's per-token scores (float64, length >= 1) into the row's score."""
    if scores.size == 0:
        raise refuse("wsp_bundle_invalid", "A practice row has no tokens, so it has no score.")
    if rule == "mean":
        return float(scores.mean())
    if rule == "max":
        return float(scores.max())
    if rule == "last":
        return float(scores[-1])
    if rule == "softmax":
        if tau <= 0:
            raise refuse("wsp_bundle_invalid", f"softmax tau must be > 0, got {tau}.")
        return float((_softmax(scores / tau) * scores).sum())
    if rule == "attention":
        if attention_logits is None:
            raise refuse(
                "wsp_bundle_invalid",
                "The attention rule needs an 'attention_query' tensor; using the scores instead "
                "would make it softmax at tau=1 under another name.",
            )
        return float((_softmax(attention_logits) * scores).sum())
    if rule == "rolling_mean_max":
        if window < 1:
            raise refuse("wsp_bundle_invalid", f"window must be >= 1, got {window}.")
        n = scores.size
        if n <= window:
            return float(scores.mean())
        cumulative = np.concatenate([[0.0], np.cumsum(scores)])
        return float(((cumulative[window:] - cumulative[:-window]) / window).max())
    raise refuse("wsp_bundle_invalid", f"Unknown rule {rule!r}; known: {', '.join(RULES)}.")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    weights: np.ndarray = np.exp(shifted)
    out: np.ndarray = weights / weights.sum()
    return out


def _rule_params(spec: dict[str, Any]) -> tuple[str, float, int]:
    params = spec.get("params") or {}
    tau = DEFAULT_TAU if params.get("tau") is None else float(params["tau"])
    window = DEFAULT_WINDOW if params.get("window") is None else int(params["window"])
    return spec["rule"], tau, window


def _row_tokens(activations: np.ndarray, offsets: np.ndarray, r: int) -> np.ndarray:
    n_rows = offsets.size - 1
    if not 0 <= r < n_rows:
        raise refuse("wsp_bundle_invalid", f"Parity row {r} is outside the {n_rows} practice rows.")
    return np.asarray(activations[int(offsets[r]) : int(offsets[r + 1])], dtype=np.float64)


def _check_width(activations: np.ndarray, d: int) -> None:
    if activations.shape[-1] != d:
        raise refuse(
            "wsp_bundle_invalid",
            f"Practice activations are d_model={activations.shape[-1]} but the head is "
            f"d_model={d}.",
        )


def _linear_rows(
    function: dict[str, Any],
    tensors: dict[str, Tensor],
    activations: np.ndarray,
    offsets: np.ndarray,
    rows: list[int] | np.ndarray,
) -> np.ndarray:
    rule, tau, window = _rule_params(function["linear_probe"])
    head = LinearHead.from_tensors(tensors)
    _check_width(activations, head.weight.size)
    out = np.empty(len(rows), dtype=np.float32)
    for i, r in enumerate(rows):
        standard = head.standardise(_row_tokens(activations, offsets, int(r)))
        token_scores = standard @ head.weight + head.bias
        logits = None
        if rule == "attention" and head.attention_query is not None:
            logits = standard @ head.attention_query
        out[i] = np.float32(
            combine(rule, token_scores, attention_logits=logits, tau=tau, window=window)
        )
    return out


@dataclass(frozen=True)
class MlpHead:
    """An MLP probe head (feature 034, FTDD §6.4): standardise as :class:`LinearHead`, then
    ``a_i = act(norm_i(W_i a_{i-1} + b_i))`` for the hidden layers and ``W_{L-1} a + b`` for the
    output layer (width 1), one logit per token. ``norm_i`` is the identity or a LayerNorm with the
    population variance and the head's ``norm_eps``; dropout is training-only. float64."""

    mean: np.ndarray | None
    std: np.ndarray | None
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    norms: tuple[tuple[np.ndarray, np.ndarray], ...] | None
    norm_eps: float
    activation: str
    attention_query: np.ndarray | None

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, Tensor],
        block: dict[str, Any],
        prefix: str = "",
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> MlpHead:
        def arr(name: str) -> np.ndarray | None:
            t = tensors.get(prefix + name)
            return None if t is None else t.values64()

        def vec(name: str) -> np.ndarray | None:
            t = tensors.get(name)
            return None if t is None else t.values64().reshape(-1)

        activation = block.get("activation")
        if activation not in numerics.ACTIVATIONS:
            raise refuse(
                "wsp_bundle_invalid",
                f"Unknown activation {activation!r}; known: {', '.join(numerics.ACTIVATIONS)}.",
            )
        depth = len(block.get("widths") or []) + 1
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(depth):
            w, b = arr(f"layers.{i}.weight"), arr(f"layers.{i}.bias")
            if w is None or b is None or w.ndim != 2:
                raise refuse(
                    "wsp_bundle_invalid",
                    f"An mlp_probe head needs a 2-D {prefix}layers.{i}.weight and its bias.",
                    tensor=f"{prefix}layers.{i}.weight",
                )
            layers.append((w, b.reshape(-1)))
        norms = None
        if block.get("norm") == "layernorm":
            pairs = []
            for i in range(depth - 1):
                g, be = arr(f"layers.{i}.norm.weight"), arr(f"layers.{i}.norm.bias")
                if g is None or be is None:
                    raise refuse(
                        "wsp_bundle_invalid",
                        f"norm layernorm needs {prefix}layers.{i}.norm.weight and .bias.",
                        tensor=f"{prefix}layers.{i}.norm.weight",
                    )
                pairs.append((g.reshape(-1), be.reshape(-1)))
            norms = tuple(pairs)
        return cls(
            mean=vec("mean") if mean is None else mean,
            std=vec("std") if std is None else std,
            layers=tuple(layers),
            norms=norms,
            norm_eps=float(block.get("norm_eps") or 1e-5),
            activation=activation,
            attention_query=vec("attention_query"),
        )

    @property
    def d_model(self) -> int:
        return int(self.layers[0][0].shape[1])

    def standardise(self, z: np.ndarray) -> np.ndarray:
        return LinearHead.standardise(self, z)  # type: ignore[arg-type]

    def token_logits(self, standard: np.ndarray) -> np.ndarray:
        """``(T, d)`` standardised activations to ``(T,)`` logits."""
        act = numerics.ACTIVATIONS[self.activation]
        a = standard
        for i, (w, b) in enumerate(self.layers[:-1]):
            pre = a @ w.T + b
            if self.norms is not None:
                gamma, beta = self.norms[i]
                pre = numerics.layer_norm(pre, gamma, beta, self.norm_eps)
            a = act(pre)
        w, b = self.layers[-1]
        out: np.ndarray = (a @ w.T + b).reshape(-1)
        return out


def _mlp_rows(
    function: dict[str, Any],
    tensors: dict[str, Tensor],
    activations: np.ndarray,
    offsets: np.ndarray,
    rows: list[int] | np.ndarray,
) -> np.ndarray:
    block = function.get("mlp_probe") or {}
    rule, tau, window = _rule_params(block)
    head = MlpHead.from_tensors(tensors, block)
    _check_width(activations, head.d_model)
    out = np.empty(len(rows), dtype=np.float32)
    for i, r in enumerate(rows):
        standard = head.standardise(_row_tokens(activations, offsets, int(r)))
        logits = None
        if rule == "attention" and head.attention_query is not None:
            logits = standard @ head.attention_query
        out[i] = np.float32(
            combine(
                rule, head.token_logits(standard), attention_logits=logits, tau=tau, window=window
            )
        )
    return out


#: The composition rules of a barrier head (034 FR-034.21): ``lse`` only. ``min`` had no
#: producer and was narrowed away before run schema revision 12 was first pushed (D50b,
#: operator 2026-12-28; review 034-B).
MERGES = ("lse",)


@dataclass(frozen=True)
class BarrierHead:
    """A barrier probe head (feature 034-B, FR-034.21; FTDD 6.4): K sub-barriers, each an
    :class:`MlpHead` over ONE shared standardisation (``mean``, ``std``), composed per token as
    ``B = -(1/kappa) * ln sum_k exp(-kappa (b_k - delta))`` (``lse``, delta once, inside; computed
    with the max shift). The token score is ``-B`` and the
    per-barrier token score ``delta - b_k`` (miWorkbench 070's sign, D23); a row's score is the
    maximum over its tokens. float64 arithmetic."""

    mean: np.ndarray | None
    std: np.ndarray | None
    barriers: tuple[MlpHead, ...]
    kappa: float
    delta: float
    merge: str

    @classmethod
    def from_tensors(cls, tensors: dict[str, Tensor], block: dict[str, Any]) -> BarrierHead:
        k_count = len(block.get("barriers") or [])
        if k_count < 1:
            raise refuse("wsp_bundle_invalid", "A barrier_probe head needs at least one barrier.")
        kappa, delta = float(block.get("kappa", 0.0)), float(block.get("delta", 0.0))
        if not (np.isfinite(kappa) and kappa > 0) or not np.isfinite(delta):
            raise refuse(
                "wsp_bundle_invalid",
                f"A barrier head needs a finite kappa > 0 and a finite delta (kappa={kappa}, "
                f"delta={delta}).",
            )
        merge = str(block.get("merge", "lse"))
        if merge not in MERGES:
            raise refuse(
                "wsp_bundle_invalid",
                f"Unknown barrier merge {merge!r}; known: {', '.join(MERGES)}.",
            )

        def vec(name: str) -> np.ndarray | None:
            t = tensors.get(name)
            return None if t is None else t.values64().reshape(-1)

        mean, std = vec("mean"), vec("std")
        subs = tuple(
            MlpHead.from_tensors(tensors, block, prefix=f"barrier.{k}.", mean=mean, std=std)
            for k in range(k_count)
        )
        return cls(mean=mean, std=std, barriers=subs, kappa=kappa, delta=delta, merge=merge)

    @property
    def d_model(self) -> int:
        return self.barriers[0].d_model

    @property
    def k(self) -> int:
        return len(self.barriers)

    def standardise(self, z: np.ndarray) -> np.ndarray:
        return LinearHead.standardise(self, z)  # type: ignore[arg-type]

    def per_barrier(self, acts: np.ndarray) -> np.ndarray:
        """``(T, d)`` raw activations to ``(K, T)`` sub-barrier values ``b_k``, one
        standardisation shared by every sub-barrier."""
        standard = self.standardise(np.asarray(acts, dtype=np.float64))
        return np.stack([sub.token_logits(standard) for sub in self.barriers])

    def compose(self, b: np.ndarray) -> np.ndarray:
        """``(K, T)`` sub-barrier values to ``(T,)`` composed B."""
        x = -self.kappa * (b - self.delta)
        m = x.max(axis=0)
        out: np.ndarray = -(m + np.log(np.exp(x - m).sum(axis=0))) / self.kappa
        return out

    def composed(self, acts: np.ndarray) -> np.ndarray:
        """``(T, d)`` to ``(T,)`` B."""
        return self.compose(self.per_barrier(acts))

    def row_scores(self, acts: np.ndarray) -> tuple[float, np.ndarray]:
        """One row's tokens to its score ``s = max_t(-B)`` and the ``(K,)`` per-barrier scores
        ``s_k = max_t(delta - b_k)`` (float64; callers round to float32)."""
        b = self.per_barrier(acts)
        if b.shape[1] == 0:
            raise refuse("wsp_bundle_invalid", "A practice row has no tokens, so it has no score.")
        return float((-self.compose(b)).max()), (self.delta - b).max(axis=1)


def barrier_row_scores(
    function: dict[str, Any],
    tensors: dict[str, Tensor],
    activations: np.ndarray,
    offsets: np.ndarray,
    rows: list[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """A barrier function's row scores ``s`` (``(n,)``) and per-barrier scores ``s_k``
    (``(K, n)``), float32, for ``rows`` of the practice set (034 FTID 3.4)."""
    head = BarrierHead.from_tensors(tensors, function.get("barrier") or {})
    _check_width(activations, head.d_model)
    s = np.empty(len(rows), dtype=np.float32)
    s_k = np.empty((head.k, len(rows)), dtype=np.float32)
    for i, r in enumerate(rows):
        row, per = head.row_scores(_row_tokens(activations, offsets, int(r)))
        s[i] = np.float32(row)
        s_k[:, i] = per.astype(np.float32)
    return s, s_k


def _barrier_rows(
    function: dict[str, Any],
    tensors: dict[str, Tensor],
    activations: np.ndarray,
    offsets: np.ndarray,
    rows: list[int] | np.ndarray,
) -> np.ndarray:
    return barrier_row_scores(function, tensors, activations, offsets, rows)[0]


#: Function kind -> row scorer (034 IC-1: a dispatch dict, never a branch on a kind's name).
#: Its keys are the function kinds of ``wsp.models.KIND_SPECS`` this evaluator scores; a test
#: pins them. A kind absent here is refused ``wsp_phase_not_enabled``.
HEADS: dict[str, Callable[..., np.ndarray]] = {
    "linear_probe/v1": _linear_rows,
    "mlp_probe/v1": _mlp_rows,
    "barrier_probe/v1": _barrier_rows,
}


def score_rows(
    function: dict[str, Any],
    tensors: dict[str, Tensor],
    activations: np.ndarray,
    offsets: np.ndarray,
    rows: list[int] | np.ndarray,
) -> np.ndarray:
    """Scores for ``rows`` of the practice set, as float32, by function kind (:data:`HEADS`)."""
    scorer = HEADS.get(str(function.get("kind")))
    if scorer is None:
        raise refuse(
            "wsp_phase_not_enabled",
            f"Function kind {function.get('kind')!r} is not evaluated in this phase; "
            "sae/v1 opens with WSP_SAE_ENABLED in phase 4.",
        )
    return scorer(function, tensors, activations, offsets, rows)


@dataclass(frozen=True)
class ParityReport:
    ok: bool
    worst_row: int
    worst_abs_diff: float
    tolerance: float
    scores: list[float]
    #: ``parity.relative_tolerance`` (028 FR-028.24); 0 when the bundle omits it.
    relative_tolerance: float = 0.0
    #: The worst row's allowance, ``tolerance + relative_tolerance * |expected|``.
    worst_bound: float = 0.0


def parity(
    function: dict[str, Any],
    tensors: dict[str, Tensor],
    activations: np.ndarray,
    offsets: np.ndarray,
    scored: np.ndarray | None = None,
) -> ParityReport:
    """Reproduce ``function.parity``; report the worst row. ``scored`` (debt item 9,
    2026-12-27) is the parity rows' scores already measured on a card; by default this
    evaluator scores them.

    A row passes when ``|got - expected| <= tolerance + relative_tolerance * |expected|``
    (028 FR-028.24; ``wsp-scoring-tolerance-cases.json``). ``relative_tolerance`` absent is 0,
    the absolute-only rule of every bundle sealed before it. The worst row is the one with
    the largest ``diff / bound``, not the largest ``diff``: a large score may differ more and
    still pass.
    """
    spec = function["parity"]
    rows = list(spec["rows"])
    expected = np.asarray(spec["scores"], dtype=np.float64)
    if expected.size != len(rows) or not rows:
        raise refuse(
            "wsp_bundle_invalid", "function.parity has rows and scores of different lengths."
        )
    got = (
        score_rows(function, tensors, activations, offsets, rows).astype(np.float64)
        if scored is None
        else np.asarray(scored, dtype=np.float64)
    )
    diff = np.abs(got - expected)
    diff = np.where(np.isfinite(diff), diff, np.inf)
    tolerance = float(spec["tolerance"])
    relative_tolerance = float(spec.get("relative_tolerance", 0.0))
    bound = tolerance + relative_tolerance * np.abs(expected)
    worst = int(np.argmax(diff / bound))
    return ParityReport(
        ok=bool(np.all(diff <= bound)),
        worst_row=int(rows[worst]),
        worst_abs_diff=float(diff[worst]),
        tolerance=tolerance,
        scores=[float(s) for s in got],
        relative_tolerance=relative_tolerance,
        worst_bound=float(bound[worst]),
    )


def require_parity(report: ParityReport) -> None:
    if not report.ok:
        raise refuse(
            "wsp_bundle_parity_failed",
            f"miForge's evaluator does not reproduce the bundle's parity scores: practice row "
            f"{report.worst_row} differs by {report.worst_abs_diff:.3g} (allowed "
            f"{report.worst_bound:.3g}: tolerance {report.tolerance:.3g} + relative tolerance "
            f"{report.relative_tolerance:.3g} x |score|). The bundle's function, tensors or "
            "practice files disagree.",
            worst_row=report.worst_row,
            worst_abs_diff=report.worst_abs_diff if np.isfinite(report.worst_abs_diff) else None,
        )
