"""The practice measure on a CUDA card (2026-12-27).

Found live 2026-12-26: a re-score spent over three hours in :func:`wsp.evaluate.material` building
the D29 selection-matched controls. K = 30 directions in two variants is 60 controls; each is one
scale probe and up to nine ladder steps, and each of those scored EVERY practice row with the numpy
evaluator (:func:`wsp.weight_ops.evaluator.score_rows`, a Python loop over rows in float64) on the
``default`` worker's CPU: about 600 full passes, 16 cores pegged, 35 GB resident, nothing reported.

This module scores the same ``linear_probe/v1`` function on a card, for many heads at once:

* The practice activations are STREAMED through the card in whole-row chunks sized from its free
  memory at each call (2026-12-27: an 8B bundle's set needed ~34 GiB on a 24 GiB card, so the
  first design, resident once, refused live). One call is one pass over the rows for every head it
  is given; :func:`wsp.weight_ops.control.streamed_controls` builds all controls in two passes.
  The stored dtype (float16 or float32) widens to float64 exactly.
* ``standardise(z) . w + b`` is rewritten as ``z . w' + c`` with ``w' = w / std`` (zero on a
  degenerate channel, as the evaluator zeroes it) and ``c = b - mean . w'``; the attention logits
  the same way with ``q``. So H heads are ONE matmul of the activations against a ``d x H`` matrix
  (float64, per chunk), and every head of a pass shares the one read of the rows.
* The six rules combine per row with segment reductions; the row score is rounded to float32, the
  owner's dtype, exactly as the evaluator rounds it.

034 (D29, FTDD 6.4a): the kind table :data:`DEVICE_KINDS` holds how a card scores each function
kind, keyed as ``evaluator.HEADS``: ``linear_probe/v1`` folds as above; ``mlp_probe/v1`` runs
each head layer by layer in float64 on the chunk, its standardisation applied, never folded.

Equal to the numpy evaluator within float64 rounding (the sum order differs), then the same float32
rounding; ``tests/unit/wsp/test_practice_device.py`` pins it. Without CUDA the caller keeps the
numpy evaluator (:class:`wsp.evaluate.PracticeMeasure`); a run never switches device midway.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.errors import refuse
from wsp.weight_ops.evaluator import (
    DEFAULT_TAU,
    DEFAULT_WINDOW,
    EPS,
    RULES,
    BarrierHead,
    LinearHead,
    MlpHead,
)
from wsp.weight_ops.tensor import Tensor

log = logging.getLogger(__name__)

#: Head-room kept free on the card beyond what this measure needs (allocator, other tenants).
HEADROOM = 0.15
#: Float64 intermediates per token per head column in ``_combine`` (scores, logits, weights,
#: products, masks): the per-token cost of a column, in units of 8 bytes.
COLUMN_WORDS = 6
#: The most of the budget one group of heads' weights may take; the rest streams the rows.
HEAD_SHARE = 0.5

#: ``progress(done, total)`` over the chunks of one streamed pass; it may raise to stop.
ChunkProgress = Callable[[int, int], None]


@dataclass(frozen=True)
class MeasureDevice:
    """Where the practice measure runs: ``cpu`` (the numpy evaluator) or one CUDA card by UUID."""

    kind: str  # "cpu" or "cuda"
    gpu_uuid: str | None = None
    name: str | None = None
    #: The torch ordinal, matched to the UUID in THIS process; never recorded.
    torch_index: int | None = None

    def record(self) -> dict[str, Any]:
        """What the job records: the card's UUID and name, never an index."""
        return {"kind": self.kind, "gpu_uuid": self.gpu_uuid, "name": self.name}


CPU = MeasureDevice("cpu")


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a declared dependency
        return False
    return bool(torch.cuda.is_available())


def _torch_uuid(index: int) -> str:
    import torch

    raw = str(torch.cuda.get_device_properties(index).uuid)
    return raw if raw.startswith("GPU-") else f"GPU-{raw}"


def select(request: str | None) -> MeasureDevice:
    """The card a practice measure uses, from the ``WSP_MEASURE_GPU`` setting.

    ``first`` (the default) or unset takes the visible card with the MOST FREE MEMORY, by UUID
    (D33, FR-034.16b, 2026-12-27: it was the first card in PCI bus order, which put wide heads on
    a busy card while another sat idle; miWorkbench 071's scorer picks the same way). Ties keep
    the driver's order. A ``GPU-...`` UUID pins one card (an index or a bus address is refused by
    :func:`core.gpu.resolve_device`). With no CUDA in this process the answer is :data:`CPU`, the
    numpy evaluator. The torch ordinal is found by matching the card's UUID, never assumed from an
    index.
    """
    if not cuda_available():
        return CPU
    from core import gpu

    if request in ("first", "", None):
        devices = gpu.list_devices()
        if not devices:
            raise refuse(
                "no_cuda_device_visible",
                "torch sees CUDA but nvidia-smi lists no device; refusing rather than guessing.",
            )
        try:
            free = gpu.free_memory_by_uuid()
        except Exception:  # an unreadable free-memory column: the driver's order decides
            log.warning("wsp measure: free memory unreadable; first listed card", exc_info=True)
            free = {}
        device = max(devices, key=lambda d: free.get(d.uuid, -1))
    else:
        device = gpu.resolve_device(request)
    import torch

    for index in range(torch.cuda.device_count()):
        if _torch_uuid(index) == device.uuid:
            return MeasureDevice("cuda", device.uuid, device.name, index)
    raise refuse(
        "gpu_uuid_not_present",
        f"nvidia-smi lists {device.uuid} but this process's CUDA does not see it (check "
        "CUDA_VISIBLE_DEVICES); refusing rather than measuring on another card.",
        request=request,
    )


def _check_rule(function: dict[str, Any]) -> tuple[str, float, int]:
    """The rule of a function this module scores: any kind of :data:`DEVICE_KINDS` (034 D29;
    defect 0.5(f), 2026-12-27: every kind but ``linear_probe/v1`` was refused with
    ``wsp_phase_not_enabled``, not a fallback code, so an MLP head on a CUDA host failed the
    measure instead of reaching the card). A kind outside the table still refuses."""
    card = DEVICE_KINDS.get(str(function.get("kind")))
    if card is None:
        raise refuse(
            "wsp_phase_not_enabled",
            f"Function kind {function.get('kind')!r} is not evaluated in this phase; "
            "sae/v1 opens with WSP_SAE_ENABLED in phase 4.",
        )
    spec = function[card.block]
    rule = card.rule or spec["rule"]
    params = spec.get("params") or {}
    tau = DEFAULT_TAU if params.get("tau") is None else float(params["tau"])
    window = DEFAULT_WINDOW if params.get("window") is None else int(params["window"])
    if rule not in RULES:
        raise refuse("wsp_bundle_invalid", f"Unknown rule {rule!r}; known: {', '.join(RULES)}.")
    if rule == "softmax" and tau <= 0:
        raise refuse("wsp_bundle_invalid", f"softmax tau must be > 0, got {tau}.")
    if rule == "rolling_mean_max" and window < 1:
        raise refuse("wsp_bundle_invalid", f"window must be >= 1, got {window}.")
    return rule, tau, window


def folded(head: LinearHead, vector: np.ndarray) -> tuple[np.ndarray, float]:
    """``standardise(z) . v == z . v' - mean . v'``: returns ``(v', mean . v')``."""
    v = vector
    if head.std is not None:
        degenerate = np.abs(head.std) <= EPS
        v = np.where(degenerate, 0.0, v / np.where(degenerate, 1.0, head.std))
    shift = 0.0 if head.mean is None else float(head.mean @ v)
    return v, shift


def _width_check(d_model: int, width: int) -> None:
    if width != d_model:
        raise refuse(
            "wsp_bundle_invalid",
            f"Practice activations are d_model={d_model} but the head is d_model={width}.",
        )


def _attention_check(rule: str, queries: list[np.ndarray | None]) -> None:
    if rule == "attention" and any(q is None for q in queries):
        raise refuse(
            "wsp_bundle_invalid",
            "The attention rule needs an 'attention_query' tensor; using the scores instead "
            "would make it softmax at tau=1 under another name.",
        )


class _LinearCard:
    """``linear_probe/v1`` on a card: standardisation FOLDED into one ``d x H`` matmul."""

    block = "linear_probe"
    rule: str | None = None

    def __init__(self, function: dict[str, Any], heads: list[dict[str, Tensor]], d: int, rule: str):
        parsed = [LinearHead.from_tensors(t) for t in heads]
        for head in parsed:
            _width_check(d, head.weight.size)
        self.attention = rule == "attention"
        _attention_check(rule, [h.attention_query for h in parsed])
        columns, consts = [], []
        for head in parsed:
            w, shift = folded(head, head.weight)
            columns.append(w)
            consts.append(head.bias - shift)
        self.n = len(parsed)
        if self.attention:
            for head in parsed:
                q, shift = folded(head, np.asarray(head.attention_query))
                columns.append(q)
                consts.append(-shift)
        self.stacked = np.stack(columns, axis=1)
        self.consts = np.asarray(consts, dtype=np.float64)
        self.columns = int(self.stacked.shape[1])
        #: One ``(T, columns)`` product and nothing else beside the chunk's tokens.
        self.hidden_words = 0
        self.matrix_bytes = int(self.stacked.nbytes + 8 * len(consts))

    def to(self, device: Any) -> None:
        import torch

        self.matrix = torch.as_tensor(self.stacked, device=device)
        self.const = torch.as_tensor(self.consts, device=device)

    def token_scores(self, z64: Any) -> tuple[Any, Any]:
        per_token = z64 @ self.matrix
        per_token += self.const
        return per_token[:, : self.n], per_token[:, self.n :] if self.attention else None


def _on(a: np.ndarray | None, device: Any) -> Any:
    import torch

    return None if a is None else torch.as_tensor(a, dtype=torch.float64, device=device)


def _standardisation(
    mean: np.ndarray | None, std: np.ndarray | None, on: _OnCard
) -> dict[str, Any]:
    """The evaluator's standardisation, ``where(|std| <= EPS, 0, (z - mean) / std)``, on card."""
    import torch

    degenerate = divisor = None
    if std is not None:
        flags = np.abs(std) <= EPS
        degenerate = torch.as_tensor(flags, device=on.device)
        divisor = _on(np.where(flags, 1.0, std), on.device)
    return {"mean": on(mean), "divisor": divisor, "degenerate": degenerate}


def _standard_words(mean: np.ndarray | None, std: np.ndarray | None, d: int) -> int:
    """Words per token :func:`_standardise` allocates: one ``(T, d)`` copy, or none at all."""
    return 0 if mean is None and std is None else d


def _standardise(z64: Any, st: dict[str, Any]) -> Any:
    """``(T, d)`` float64 tokens standardised in ONE new ``(T, d)`` tensor, worked in place (none
    without a mean and a std: then the tokens themselves, which the caller must not change)."""
    if st["mean"] is None and st["divisor"] is None:
        return z64
    if st["mean"] is not None:
        out = z64 - st["mean"]
        if st["divisor"] is not None:
            out.div_(st["divisor"])
    else:
        out = z64 / st["divisor"]
    if st["degenerate"] is not None:
        out.masked_fill_(st["degenerate"], 0.0)
    return out


def _activation_(name: str, x: Any) -> Any:
    """The activations of :mod:`wsp_worker.numerics` in place on ``x`` (float64), in the same
    operation order, with at most ONE temporary the width of ``x`` (none for relu)."""
    import torch

    if name == "relu":
        return x.clamp_min_(0.0)
    if name == "gelu":  # 0.5 x (1 + erf(x / sqrt 2))
        t = x * 0.7071067811865476
        t.erf_()
        t += 1.0
    elif name == "gelu_tanh":  # 0.5 x (1 + tanh(c (x + 0.044715 x x x)))
        t = x * 0.044715
        t *= x
        t *= x
        t += x
        t *= 0.7978845608028654
        t.tanh_()
        t += 1.0
    elif name == "silu":  # x / (1 + exp(-x))
        t = torch.neg(x)
        t.exp_()
        t += 1.0
        return x.div_(t)
    else:
        raise refuse("wsp_bundle_invalid", f"Unknown activation {name!r}.")
    x *= 0.5
    x *= t
    return x


def _layer_norm_(x: Any, gamma: Any, beta: Any, eps: float) -> None:
    """``numerics.layer_norm`` in place: the population variance, ``centred / sqrt(var + eps) *
    gamma + beta``; one temporary the width of ``x`` (the square) and one word per token."""
    mu = x.mean(dim=-1, keepdim=True)
    x -= mu
    del mu
    var = (x * x).mean(dim=-1, keepdim=True)
    var += eps
    var.sqrt_()
    x /= var
    x *= gamma
    x += beta


class _Once:
    """One tensor's float64 values, widened ONCE for every head that holds the tensor."""

    def __init__(self, tensor: Tensor) -> None:
        self._values = tensor.values64()

    def values64(self) -> np.ndarray:
        return self._values


def _widened_once(heads: list[dict[str, Tensor]]) -> list[dict[str, Any]]:
    """``heads`` with every tensor OBJECT they share widened once: an evaluation's controls are
    the parent's tensors with one or two replaced, so the rest is one copy on the host, one on
    the card (:class:`_OnCard`) and one computation (:func:`_common_prefix`)."""
    once = {id(t): _Once(t) for t in {id(t): t for h in heads for t in h.values()}.values()}
    return [{name: once[id(t)] for name, t in head.items()} for head in heads]


#: What tells two heads' arrays apart: the memory they view (``reshape(-1)`` keeps it). Valid
#: while the parsed heads hold the arrays, which is as long as a card lives.
ArrayKey = tuple[int, int]


def _key(array: np.ndarray | None) -> ArrayKey | None:
    if array is None:
        return None
    return int(array.__array_interface__["data"][0]), int(array.size)


class _OnCard:
    """Arrays copied to the device once each, however many heads name them."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self._held: dict[tuple[ArrayKey | None, tuple[int, ...]], Any] = {}

    def __call__(self, array: np.ndarray | None) -> Any:
        if array is None:
            return None
        key = (_key(array), array.shape)
        if key not in self._held:
            self._held[key] = _on(array, self.device)
        return self._held[key]


def _distinct_bytes(arrays: list[np.ndarray]) -> int:
    """Float64 bytes of the distinct arrays: what :class:`_OnCard` puts on the card."""
    return 8 * sum(size for _ptr, size in {k for k in map(_key, arrays) if k is not None})


def _layer_keys(head: MlpHead) -> list[Any]:
    """Per layer, what its output depends on besides its input."""
    norms: Any = head.norms or [(None, None)] * (len(head.layers) - 1)
    return [
        (_key(w), _key(b), *map(_key, norms[i] if i < len(norms) else (None, None)))
        for i, (w, b) in enumerate(head.layers)
    ]


def _common_prefix(reference: MlpHead, head: MlpHead) -> int:
    """How many leading layers two heads with one standardisation share: ``head``'s input to that
    layer is the reference's. All of them means the same output."""
    shared = 0
    for a, b in zip(_layer_keys(reference), _layer_keys(head), strict=True):
        if a != b:
            break
        shared += 1
    return shared


def _families(heads: list[Any]) -> list[list[int]]:
    """Head indexes grouped by standardisation: only those heads can share anything."""
    out: dict[Any, list[int]] = {}
    for j, h in enumerate(heads):
        out.setdefault((_key(h.mean), _key(h.std)), []).append(j)
    return list(out.values())


def _tap_words(reference: MlpHead, starts: list[int]) -> int:
    """Words per token kept while other heads run their own layers: the reference's inputs they
    start from (layer 0's is the standardised copy, which the caller counts) and its output."""
    begun = {i for i in starts if i < len(reference.layers)}
    if not begun:
        return 0
    return 1 + sum(int(reference.layers[i][0].shape[1]) for i in begun if i > 0)


def _family_outputs(
    nets: list[dict[str, Any]], starts: list[int], held: list[Any]
) -> Iterator[Any]:
    """Each net's ``(T, 1)`` output, the first in full and every other from the first layer where
    it differs from the first (``starts``): the same operations on the same operands, so the same
    numbers as running each in full."""
    taps: dict[int, Any] = dict.fromkeys(starts)
    first = _chain(nets[0], held, taps=taps)
    yield first
    for net, start in zip(nets[1:], starts, strict=True):
        whole = start == len(net["layers"])
        yield first if whole else _chain(net, [taps[start]], start=start)


def _net_on(head: MlpHead, on: _OnCard) -> dict[str, Any]:
    return {
        "layers": [(on(w), on(b)) for w, b in head.layers],
        "norms": None if head.norms is None else [(on(g), on(b)) for g, b in head.norms],
        "eps": head.norm_eps,
        "activation": head.activation,
    }


def _chain(
    net: dict[str, Any], held: list[Any], start: int = 0, taps: dict[int, Any] | None = None
) -> Any:
    """One MLP's ``(T, 1)`` output from its ``(T, in)`` input, layer by layer in float64. The
    chain TAKES ``held``'s one tensor: a caller that keeps no other reference to it has it freed
    as soon as the first layer's product exists (:func:`_chain_words` counts exactly this).
    ``start`` is the layer ``held``'s tensor is the input of; ``taps`` names layers whose input is
    kept for other heads (nothing below changes an input in place)."""
    a = held.pop()
    last = len(net["layers"]) - 1
    for i in range(start, last):
        w, b = net["layers"][i]
        if taps is not None and i in taps:
            taps[i] = a
        pre = a @ w.T
        pre += b
        a = None
        if net["norms"] is not None:
            gamma, beta = net["norms"][i]
            _layer_norm_(pre, gamma, beta, net["eps"])
        a = _activation_(net["activation"], pre)
        del pre
    if taps is not None and last in taps:
        taps[last] = a
    w, b = net["layers"][-1]
    out = a @ w.T
    out += b
    return out


def _chain_words(head: MlpHead, input_words: int) -> int:
    """The peak float64 words per token :func:`_chain` holds beyond what its caller keeps:
    ``input_words`` (the input, when the chain is its only holder) beside the first layer's
    product, then per hidden layer its pre-activation with one temporary (a LayerNorm's square and
    its variance, or an activation's) and the next layer's product beside it; last the output."""
    temp = 0 if head.activation == "relu" else 1
    outs = [int(w.shape[0]) for w, _b in head.layers]
    peak, previous = 0, input_words
    for out in outs[:-1]:
        peak = max(peak, previous + out)
        if head.norms is not None:
            peak = max(peak, 2 * out + 1)
        peak = max(peak, (1 + temp) * out)
        previous = out
    return max(peak, previous + outs[-1])


class _MlpCard:
    """``mlp_probe/v1`` on a card (034 D29, FTDD 6.4a): per head, layer by layer in float64 on
    the chunk. Standardisation is APPLIED to the tokens, never folded into the first layer: a
    LayerNorm after that layer divides by the spread of its pre-activations, so the rounding a
    fold leaves (``z . w' - mean . w'`` cancels two large numbers) is amplified past the parity
    tolerance when the mean is large beside the spread (``test_practice_device_mlp``).

    The heads run one after another, so a pass holds ONE head's intermediates at a time:
    :attr:`hidden_words` is the largest head's peak, never width x heads (034-M debt, D41)."""

    block = "mlp_probe"
    #: The rule comes from the function's block (``mlp_probe.rule``).
    rule: str | None = None

    def __init__(self, function: dict[str, Any], heads: list[dict[str, Tensor]], d: int, rule: str):
        block = function.get(self.block) or {}
        self.parsed = [MlpHead.from_tensors(t, block) for t in _widened_once(heads)]
        for head in self.parsed:
            _width_check(d, head.d_model)
        self.attention = rule == "attention"
        _attention_check(rule, [h.attention_query for h in self.parsed])
        self.n = len(self.parsed)
        self.columns = 2 * self.n if self.attention else self.n
        #: Float64 words per token one head holds at its peak beyond the chunk's tokens and the
        #: score columns: the standardised copy, then its chain (:func:`_chain_words`).
        #: Heads that share layers: a family keeps the standardised copy and the inputs its other
        #: heads start from beside the widest chain.
        self.families = [
            (f, [_common_prefix(self.parsed[f[0]], self.parsed[j]) for j in f[1:]])
            for f in _families(self.parsed)
        ]
        self.hidden_words = max(self._family_words(f, starts, d) for f, starts in self.families)
        self.matrix_bytes = _distinct_bytes(
            [a for h in self.parsed for pair in h.layers for a in pair]
        ) + sum(16 * self.parsed[f[0]].d_model for f, _starts in self.families)

    def _family_words(self, family: list[int], starts: list[int], d: int) -> int:
        first = self.parsed[family[0]]
        standard = _standard_words(first.mean, first.std, d)
        from_start = 0 in starts  # then the standardised copy outlives the first head's chain
        kept = _tap_words(first, starts) + (standard if from_start else 0)
        chains = [_chain_words(first, 0 if from_start else standard)]
        for j, start in zip(family[1:], starts, strict=True):
            if start < len(first.layers):
                chains.append(_chain_words(self.parsed[j], 0))
        return kept + max(chains)

    def to(self, device: Any) -> None:
        on = _OnCard(device)
        self.on_card: list[dict[str, Any]] = [
            {**_net_on(h, on), "query": on(h.attention_query)} for h in self.parsed
        ]
        self.standards = [
            _standardisation(self.parsed[f[0]].mean, self.parsed[f[0]].std, on)
            for f, _starts in self.families
        ]

    def token_scores(self, z64: Any) -> tuple[Any, Any]:
        import torch

        tokens = z64.shape[0]
        s = torch.empty((tokens, self.n), dtype=torch.float64, device=z64.device)
        logits = (
            torch.empty((tokens, self.n), dtype=torch.float64, device=z64.device)
            if self.attention
            else None
        )
        for (family, starts), st in zip(self.families, self.standards, strict=True):
            standard = _standardise(z64, st)
            if logits is not None:
                for j in family:
                    logits[:, j] = standard @ self.on_card[j]["query"]
            nets = [self.on_card[j] for j in family]
            held = [standard]
            del standard
            for j, out in zip(family, _family_outputs(nets, starts, held), strict=True):
                s[:, j] = out.reshape(-1)
                del out
        return s, logits


def _merge_(b: Any, kappa: float, delta: float, merge: str) -> Any:
    """``(T, K)`` sub-barrier values to the ``(T,)`` token score ``-B``, worked in place on ``b``
    (which it spends): ``lse`` as ``(m + ln sum_k exp(x_k - m)) / kappa`` with
    ``x = -kappa (b - delta)`` and ``m = max_k x_k`` (the evaluator's ``-B``, the same operations).
    Two words per token beside ``b``. ``merge`` is ``lse`` (D50b: the only merge)."""
    import torch

    if merge != "lse":
        raise ValueError(f"barrier merge {merge!r} is not lse")
    b -= delta
    b *= -kappa
    m = torch.amax(b, dim=1, keepdim=True)
    b -= m
    b.exp_()
    total = b.sum(dim=1)
    total.log_()
    total += m.reshape(-1)
    total /= kappa
    return total


class _BarrierCard:
    """``barrier_probe/v1`` on a card (034-B FTASKS 11.9, FR-034.21): per head, ONE shared
    standardisation, the K sub-barrier MLPs one after another into a ``(T, K)`` block, then the
    merge (``lse``: ``-B = (m + ln sum exp(x - m)) / kappa`` with ``x = -kappa (b - delta)``),
    in place: the token score ``-B`` the evaluator's
    :class:`BarrierHead` gives. A row's score is the maximum over its tokens, so the rule is
    ``max`` whatever the block says (it names none)."""

    block = "barrier"
    rule: str | None = "max"

    def __init__(self, function: dict[str, Any], heads: list[dict[str, Tensor]], d: int, rule: str):
        block = function.get(self.block) or {}
        self.parsed = [BarrierHead.from_tensors(t, block) for t in _widened_once(heads)]
        for head in self.parsed:
            _width_check(d, head.d_model)
        self.attention = False
        self.n = len(self.parsed)
        self.columns = self.n
        #: Per family of heads (one standardisation): per sub-barrier, the layer each head after
        #: the first starts from.
        self.families = [
            (
                f,
                [
                    [_common_prefix(sub, self.parsed[j].barriers[k]) for j in f[1:]]
                    for k, sub in enumerate(self.parsed[f[0]].barriers)
                ],
            )
            for f in _families(self.parsed)
        ]
        #: Per family: the standardised copy and the ``(T, heads, K)`` block beside the widest
        #: sub-barrier chain and the layer inputs kept for the family's other heads, then the
        #: merge's two words beside the block.
        self.hidden_words = max(self._family_words(f, starts, d) for f, starts in self.families)
        self.matrix_bytes = _distinct_bytes(
            [a for h in self.parsed for sub in h.barriers for pair in sub.layers for a in pair]
        ) + sum(16 * self.parsed[f[0]].d_model for f, _starts in self.families)

    def _family_words(self, family: list[int], starts: list[list[int]], d: int) -> int:
        first = self.parsed[family[0]]
        block = len(family) * first.k
        chains = max(
            _tap_words(sub, starts[k])
            + max(_chain_words(self.parsed[j].barriers[k], 0) for j in family)
            for k, sub in enumerate(first.barriers)
        )
        return max(_standard_words(first.mean, first.std, d) + block + chains, block + 2)

    def to(self, device: Any) -> None:
        on = _OnCard(device)
        self.standards = [
            _standardisation(self.parsed[f[0]].mean, self.parsed[f[0]].std, on)
            for f, _starts in self.families
        ]
        self.on_card: list[dict[str, Any]] = [
            {
                "barriers": [_net_on(sub, on) for sub in h.barriers],
                "kappa": h.kappa,
                "delta": h.delta,
                "merge": h.merge,
            }
            for h in self.parsed
        ]

    def token_scores(self, z64: Any) -> tuple[Any, Any]:
        import torch

        tokens = z64.shape[0]
        s = torch.empty((tokens, self.n), dtype=torch.float64, device=z64.device)
        for (family, starts), st in zip(self.families, self.standards, strict=True):
            standard = _standardise(z64, st)
            shape = (tokens, len(family), len(starts))
            b = torch.empty(shape, dtype=torch.float64, device=z64.device)
            for k, begin in enumerate(starts):
                nets = [self.on_card[j]["barriers"][k] for j in family]
                for i, out in enumerate(_family_outputs(nets, begin, [standard])):
                    b[:, i, k] = out.reshape(-1)
                    del out
            del standard
            for i, j in enumerate(family):
                h = self.on_card[j]
                s[:, j] = _merge_(b[:, i], h["kappa"], h["delta"], h["merge"])
            del b
        return s, None


#: Function kind -> how a card scores it (034 IC-1, D29): the same keys as
#: ``wsp.weight_ops.evaluator.HEADS`` for the kinds a card runs; a test pins the two. A kind
#: absent here is refused ``wsp_phase_not_enabled`` (:func:`_check_rule`).
DEVICE_KINDS: dict[str, Any] = {
    "linear_probe/v1": _LinearCard,
    "mlp_probe/v1": _MlpCard,
    "barrier_probe/v1": _BarrierCard,
}


class DevicePractice:
    """The practice rows STREAMED through one card in row chunks, many heads per chunk.

    2026-12-27, live: the 8B bundle's practice set needed ~34 GiB on a 24 GiB card, so holding it
    resident could never work. The rows stay on the host (the bundle's read-only memmap) and go to
    the card a chunk at a time through one pinned staging buffer. A chunk is a run of WHOLE rows
    (rows are independent and each rule combines tokens within a row), sized at each call from the
    card's free memory less :data:`HEADROOM`, the head matrix and a float64 workspace per token per
    head column. Only a single row that cannot fit refuses
    ``wsp_measure_device_memory_insufficient``.
    ``budget_bytes`` (tests, and torch's CPU device) replaces the free-memory reading.
    """

    def __init__(
        self,
        function: dict[str, Any],
        activations: np.ndarray,
        offsets: np.ndarray,
        device: MeasureDevice,
        *,
        torch_device: Any = None,
        budget_bytes: int | None = None,
    ) -> None:
        import torch

        self.function = function
        self.rule, self.tau, self.window = _check_rule(function)
        self.device = device
        self.torch_device = torch_device or torch.device(f"cuda:{device.torch_index}")
        self.activations = activations
        self.d_model = int(activations.shape[1])
        self.offsets = np.asarray(offsets, dtype=np.int64)
        lengths = np.diff(self.offsets)
        if lengths.size and int(lengths.min()) <= 0:
            raise refuse("wsp_bundle_invalid", "A practice row has no tokens, so it has no score.")
        self.lengths = lengths
        self.n_rows = int(lengths.size)
        self.itemsize = int(np.dtype(activations.dtype).itemsize)
        self.torch_dtype = torch.float16 if self.itemsize == 2 else torch.float32
        self.budget_bytes = budget_bytes
        self._staging: Any = None
        #: Float64 words per token the current pass's card holds beyond the tokens and the score
        #: columns (the largest head's peak; 0 for linear).
        self.hidden_words = 0
        #: Streamed passes made, and chunks in the last one (read by tests and the timing).
        self.passes = 0
        self.last_chunks = 0

    # -- planning -------------------------------------------------------------------------------

    def _budget(self, matrix_bytes: int) -> int:
        if self.budget_bytes is not None:
            return self.budget_bytes - matrix_bytes
        if self.device.kind != "cuda":  # torch's CPU device (tests): host memory
            return 1 << 62
        import torch

        # Blocks torch keeps from an earlier pass read as used; hand them back before measuring.
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info(self.device.torch_index)
        return int(free * (1.0 - HEADROOM)) - matrix_bytes

    def per_token_bytes(self, columns: int) -> int:
        """Card bytes one token costs: its stored row, widened to float64, the workspace, and the
        card's :attr:`hidden_words` (one head's peak: the heads of a pass run one after another,
        so it is never multiplied by the heads; 034-M debt, D41)."""
        return (
            self.d_model * (self.itemsize + 8)
            + 8 * columns * COLUMN_WORDS
            + 8 * self.hidden_words
            + 64
        )

    def plan(self, columns: int, matrix_bytes: int) -> list[tuple[int, int]]:
        """Row ranges ``[r0, r1)`` whose tokens fit the budget; refuses a row that alone cannot."""
        budget = self._budget(matrix_bytes)
        limit = budget // self.per_token_bytes(columns)
        widest = int(self.lengths.max()) if self.n_rows else 0
        if widest > limit or limit < 1:
            need = widest * self.per_token_bytes(columns) + matrix_bytes
            raise refuse(
                "wsp_measure_device_memory_insufficient",
                f"One practice row ({widest} tokens) with {columns} head columns needs about "
                f"{need / 2**30:.2f} GiB on {self.device.gpu_uuid} ({self.device.name}) and the "
                f"budget is {max(budget, 0) / 2**30:.2f} GiB. Nothing was scored; free the card, "
                "or name another with WSP_MEASURE_GPU.",
                gpu_uuid=self.device.gpu_uuid,
                need_bytes=int(need),
                budget_bytes=int(max(budget, 0)),
            )
        chunks: list[tuple[int, int]] = []
        r0 = 0
        while r0 < self.n_rows:
            start = int(self.offsets[r0])
            # The last row whose end still fits from this chunk's first token.
            r1 = int(np.searchsorted(self.offsets, start + limit, side="right")) - 1
            r1 = max(r0 + 1, min(r1, self.n_rows))
            chunks.append((r0, r1))
            r0 = r1
        return chunks

    def groups(self, heads: list[dict[str, Tensor]]) -> list[list[dict[str, Tensor]]]:
        """``heads`` in order, split so that one group's DISTINCT weights take at most
        :data:`HEAD_SHARE` of the budget (a single head may take more: the plan decides).

        2026-12-31, live (``wspc_d831796ab802``): a 44.6 M-weight barrier's 540 ladder heads were
        counted as 540 whole copies, ~190 GiB, so every evaluation of a barrier refused on an
        EMPTY 24 GiB card and fell back to the CPU."""
        room = max(self._budget(0), 0) * HEAD_SHARE
        out: list[list[dict[str, Tensor]]] = []
        seen: set[int] = set()
        held = 0
        for head in heads:
            new = {id(t): 8 * t.size for t in head.values() if id(t) not in seen}
            if not out or held + sum(new.values()) > room:
                out.append([])
                seen, held = set(), 0
                new = {id(t): 8 * t.size for t in head.values()}
            out[-1].append(head)
            seen.update(new)
            held += sum(new.values())
        return out

    def _rows_on_card(self, r0: int, r1: int) -> Any:
        import torch

        t0, t1 = int(self.offsets[r0]), int(self.offsets[r1])
        host = np.ascontiguousarray(self.activations[t0:t1])
        source = torch.from_numpy(host)
        if self.torch_device.type != "cuda":
            return source.to(self.torch_device)
        n = host.shape[0] * self.d_model
        if self._staging is None or self._staging.numel() < n:
            self._staging = torch.empty(n, dtype=self.torch_dtype, pin_memory=True)
        staged = self._staging[:n].view(host.shape[0], self.d_model)
        staged.copy_(source)
        return staged.to(self.torch_device, non_blocking=True)

    # -- scoring --------------------------------------------------------------------------------

    def scores(
        self,
        heads: list[dict[str, Tensor]],
        *,
        progress: ChunkProgress | None = None,
    ) -> np.ndarray:
        """Row scores, ``(len(heads), n_rows)``, float32 values held as float64: one streamed pass
        over the practice rows for all ``heads``, or one per group when their weights together
        would crowd the card (:meth:`groups`). ``progress(done, chunks)`` hears each chunk of
        every pass (starting at 0) and may raise, which stops the pass between chunks."""
        import torch

        if not heads:
            return np.empty((0, self.n_rows), dtype=np.float64)
        make = DEVICE_KINDS[str(self.function.get("kind"))]
        groups = self.groups(heads)
        out = np.empty((len(heads), self.n_rows), dtype=np.float64)
        top = done = 0
        for g, group in enumerate(groups):
            card = make(self.function, group, self.d_model, self.rule)
            self.hidden_words = card.hidden_words
            chunks = self.plan(card.columns, card.matrix_bytes)
            self.last_chunks = len(chunks)
            # Later groups are planned when their turn comes: until then they count like this one.
            total = done + len(chunks) * (len(groups) - g)
            if progress is not None and g == 0:
                progress(0, total)
            card.to(self.torch_device)
            self.passes += 1
            for r0, r1 in chunks:
                z = self._rows_on_card(r0, r1)
                s, logits = card.token_scores(z.to(torch.float64))
                del z
                rows = self._combine(s, logits, r0, r1)
                scored = rows.to(torch.float32).to(torch.float64).T.cpu().numpy()
                out[top : top + card.n, r0:r1] = scored
                del s, logits, rows
                done += 1
                if progress is not None:
                    progress(done, total)
            top += card.n
            del card  # its weights leave the card before the next group's arrive
        return out

    def _segments(self, r0: int, r1: int) -> tuple[Any, Any, Any, Any]:
        import torch

        lengths = torch.as_tensor(self.lengths[r0:r1], device=self.torch_device)
        row_id = torch.repeat_interleave(torch.arange(r1 - r0, device=self.torch_device), lengths)
        ends = torch.cumsum(lengths, 0)
        return lengths.to(torch.float64), row_id, ends - 1, ends[row_id]

    @staticmethod
    def _segment_sum(values: Any, row_id: Any, rows: int) -> Any:
        import torch

        out = torch.zeros((rows, values.shape[1]), dtype=values.dtype, device=values.device)
        return out.index_add_(0, row_id, values)

    @staticmethod
    def _segment_max(values: Any, row_id: Any, rows: int) -> Any:
        import torch

        out = torch.full(
            (rows, values.shape[1]), -torch.inf, dtype=values.dtype, device=values.device
        )
        index = row_id[: values.shape[0]].unsqueeze(1).expand(-1, values.shape[1])
        return out.scatter_reduce_(0, index, values, reduce="amax", include_self=True)

    def _weighted(self, logits: Any, values: Any, row_id: Any, rows: int) -> Any:
        top = self._segment_max(logits, row_id, rows)
        weights = (logits - top[row_id]).exp()
        return self._segment_sum(weights * values, row_id, rows) / self._segment_sum(
            weights, row_id, rows
        )

    def _combine(self, s: Any, logits: Any, r0: int, r1: int) -> Any:
        import torch

        rows = r1 - r0
        lengths, row_id, last, row_end = self._segments(r0, r1)
        rule = self.rule
        if rule == "mean":
            return self._segment_sum(s, row_id, rows) / lengths.unsqueeze(1)
        if rule == "max":
            return self._segment_max(s, row_id, rows)
        if rule == "last":
            return s[last]
        if rule == "softmax":
            return self._weighted(s / self.tau, s, row_id, rows)
        if rule == "attention":
            return self._weighted(logits, s, row_id, rows)
        # rolling_mean_max: a row no longer than the window is its mean.
        w = self.window
        mean = self._segment_sum(s, row_id, rows) / lengths.unsqueeze(1)
        tokens = s.shape[0]
        if tokens < w:
            return mean
        windows = s.unfold(0, w, 1).sum(dim=-1) / w  # start i covers tokens [i, i + w)
        starts = torch.arange(windows.shape[0], device=s.device)
        valid = (starts + w) <= row_end[: windows.shape[0]]
        masked = torch.where(valid.unsqueeze(1), windows, torch.full_like(windows, -torch.inf))
        best = self._segment_max(masked, row_id, rows)
        return torch.where((lengths > w).unsqueeze(1), best, mean)


# ------------------------------------------------- opportunistic measures (debt item 9, 2026-12-27)

#: Refusals that send an opportunistic measure to the CPU instead of failing it.
FALLBACK_CODES = frozenset(
    {
        "gpu_lease_held",
        "wsp_measure_device_memory_insufficient",
        "no_cuda_device_visible",
        "gpu_uuid_not_present",
    }
)


def release_card_memory(device: MeasureDevice | None, holder: str = "") -> None:
    """Hand torch's cached card memory back to the driver once a card measure is over (success,
    refusal or fallback alike). 2026-12-28, live: after an evaluation in the API process
    ``nvidia-smi`` showed that process holding 13,808 MiB of the one 24 GB card for good: torch's
    caching allocator keeps every freed block for reuse, so nothing else could use it. Unreachable
    tensors are collected first (a DevicePractice and its head matrices die with the measure), then
    ``torch.cuda.empty_cache`` returns the unoccupied blocks. A no-op on the CPU; never raises."""
    if device is None or device.kind != "cuda":
        return
    try:
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
    except Exception:  # the release is hygiene, never the measure's outcome
        log.warning("wsp measure: card cache not released", extra={"holder": holder}, exc_info=True)


#: 2026-12-28 (D33, live ``wspc_4f9798169e85``): an EVALUATION's practice measure (``evaluate`` and
#: a re-score) moves to the CPU when the card cannot be found or cannot hold the measure; the whole
#: measure then restarts there, so one evaluation never mixes devices. ``gpu_lease_held`` is NOT
#: here: a card held by a training run still refuses the evaluation as retryable (operator
#: 2026-12-27), because the CPU measure of a large bundle can take hours.
EVALUATION_FALLBACK_CODES = FALLBACK_CODES - {"gpu_lease_held"}


def card_cannot_hold(exc: BaseException) -> str | None:
    """The reason an evaluation's practice measure leaves the card for the CPU, or None: a
    refusal in :data:`EVALUATION_FALLBACK_CODES`, or torch's CUDA out-of-memory (the card's free
    memory shrank under another tenant between the plan and the pass)."""
    from core.errors import Refusal

    if isinstance(exc, Refusal):
        return exc.code if exc.code in EVALUATION_FALLBACK_CODES else None
    if "out of memory" in str(exc).lower():
        return "cuda_out_of_memory"
    return None


def select_or_cpu(request: str | None, holder: str) -> MeasureDevice:
    """:func:`select` for an evaluation: a card that cannot be resolved
    (:data:`EVALUATION_FALLBACK_CODES`) answers :data:`CPU`, logged; any other refusal stands."""
    from core.errors import Refusal

    try:
        return select(request)
    except Refusal as refusal:
        if card_cannot_hold(refusal) is None:
            raise
        log.info("wsp measure on cpu", extra={"code": refusal.code, "holder": holder})
        return CPU


@contextlib.contextmanager
def try_card(bind: Any, request: str, holder: str) -> Iterator[MeasureDevice]:
    """A card for a SMALL measure that must never wait or fail for want of one (debt item 9:
    the editor-run practice check and the bundle-import parity check).

    The card ``request`` names (``WSP_MEASURE_GPU``: ``first`` or a ``GPU-...`` UUID) is leased to
    ``holder`` in its own session, WITHOUT waiting: no CUDA, no session ``bind``, a card leased to
    another holder (a training run) or one that cannot be resolved yields :data:`CPU` at once.
    The lease is released on the way out; its expiry frees the card if that fails."""
    from sqlalchemy.orm import Session

    from core.errors import Refusal

    try:
        device = select(request)
    except Refusal as refusal:
        if refusal.code not in FALLBACK_CODES:
            raise
        log.info("wsp measure on cpu", extra={"code": refusal.code, "holder": holder})
        device = CPU
    if device.kind != "cuda" or bind is None:
        yield CPU
        return
    from core.gpu import Device
    from workers import lease

    with Session(bind=bind) as own:
        try:
            lease.acquire(
                own,
                holder,
                device=Device(str(device.gpu_uuid), str(device.name), int(device.torch_index or 0)),
            )
        except Refusal as refusal:
            if refusal.code not in FALLBACK_CODES:
                raise
            log.info("wsp measure on cpu", extra={"code": refusal.code, "holder": holder})
            device = CPU
        except Exception:  # e.g. a database that cannot take the lease now: never fail the run
            log.warning("wsp measure lease failed; on cpu", exc_info=True)
            device = CPU
        else:
            own.commit()
    if device.kind != "cuda":
        yield CPU
        return
    try:
        yield device
    finally:
        release_card_memory(device, holder)
        try:
            with Session(bind=bind) as own:
                lease.release(own, holder, str(device.gpu_uuid))
                own.commit()
        except Exception:  # the lease's expiry frees the card if this fails
            log.warning("wsp measure lease release failed", exc_info=True)


def row_scores(
    function: dict[str, Any],
    tensors: dict[str, Tensor],
    activations: np.ndarray,
    offsets: np.ndarray,
    rows: Any,
    device: MeasureDevice,
) -> tuple[np.ndarray, MeasureDevice]:
    """``evaluator.score_rows`` for ``rows`` on ``device``, and the device that actually scored.

    On a card only the named rows are copied through it (gathered into their own offsets). A card
    that cannot hold a row, or runs out of memory, falls back to the numpy evaluator: the answer
    then names :data:`CPU`."""
    from core.errors import Refusal
    from wsp.weight_ops.evaluator import score_rows

    picked = [int(r) for r in np.asarray(rows).tolist()]
    if device.kind == "cuda" and picked:
        try:
            offsets = np.asarray(offsets, dtype=np.int64)
            starts, ends = offsets[picked], offsets[np.asarray(picked) + 1]
            pieces = [activations[int(a) : int(b)] for a, b in zip(starts, ends, strict=True)]
            gathered = np.concatenate(pieces)
            sub = np.concatenate([[0], np.cumsum(ends - starts)]).astype(np.int64)
            scored = DevicePractice(function, gathered, sub, device).scores([tensors])[0]
            return scored, device
        except Refusal as refusal:
            if refusal.code not in FALLBACK_CODES:
                raise
            log.info("wsp measure fell back to cpu", extra={"code": refusal.code})
        except Exception as exc:  # torch.cuda.OutOfMemoryError and kin: the CPU still answers
            if "out of memory" not in str(exc).lower():
                raise
            log.info("wsp measure fell back to cpu", extra={"code": "cuda_out_of_memory"})
    got = score_rows(function, tensors, activations, offsets, picked).astype(np.float64)
    return got, CPU
