"""Whether a head can change the held-out verdict at all (fix 2026-11-22, D128 round 7).

The held-out verdict (``wsp.verdict.decide``) judges a candidate by AUROC and by recall and false
alarms at the candidate's OWN bar, which miWorkbench re-cuts for every head to the probe's target
false-alarm rate. Each of those figures depends only on how the head ranks rows. So a head whose
row scores are a positive affine map of the parent's, ``s' = k * s + c`` with ``k > 0``, gets the
parent's verdict exactly. In D128 round 7 all three candidates changed only the bias, and all
three verdicts equalled the parent's bit for bit.

For a ``linear_probe/v1`` head the token score is ``z . w' + offset`` after folding in the
standardisation (``wsp_worker.scoring.fold``). The pooled row score is then a positive affine map
of the parent's when the folded weight is ``k`` times the parent's (``k > 0``) and the attention
query, if any, is unchanged, for every rule but ``softmax``: there the softmax weights see
``k * s / tau``, so only ``k == 1`` (a bias shift) keeps the ranking.

For an ``mlp_probe/v1`` head (feature 034, FTDD §6.4) only the output layer is affine in the
token logit: when every tensor but ``layers.{L-1}.weight`` and ``.bias`` is unchanged and the new
output weight is ``k`` times the parent's (``k > 0``), each token's logit is ``k * logit + c``,
and the same rules hold. A hidden-layer edit is never judged equivalent (a nonlinearity sits
between it and the score). The family is read from :mod:`wsp_worker.kinds` (a dispatch dict,
never a branch on a kind's name).

Standard library and numpy only (the worker's fence): used by the observation tools, by both
providers' ``submit`` and by ``submit_program``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from wsp_worker import kinds
from wsp_worker.scoring import HEAD_TENSORS, ScoringError, fold

#: Relative tolerance on the folded weight (a float32 vector times a constant, rounded to float32
#: again, is off by at most about 6e-8 of its norm).
RTOL = 1e-6
BIAS_SHIFT = "bias_shift"
POSITIVE_RESCALE = "positive_rescale"


@dataclass(frozen=True)
class Equivalence:
    #: ``bias_shift`` (k == 1) or ``positive_rescale`` (k > 0, k != 1).
    kind: str
    #: ``k``: the candidate's row scores are ``k * parent + shift``.
    scale: float
    shift: float
    #: The head's scorer family (034-B): picks the words :func:`describe` and the submit warning
    #: use (an MLP head's bias shift is its OUTPUT layer's).
    family: str = "linear"


def _same(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return x.shape == y.shape and bool(np.array_equal(x, y))


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    scale = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1e-300)
    return float(np.linalg.norm(a - b)) <= RTOL * scale


def _scale_of(w0: np.ndarray, w1: np.ndarray) -> float | None:
    """``k > 0`` with ``w1 == k * w0`` (within :data:`RTOL`), else ``None``; ``1`` when both are
    zero."""
    norm0 = float(w0 @ w0)
    if norm0 == 0.0:
        return 1.0 if float(np.linalg.norm(w1)) == 0.0 else None
    k = float(w1 @ w0) / norm0
    return k if k > 0.0 and _close(w1, k * w0) else None


def _result(rule: str, k: float, shift_of: Any, family: str = "linear") -> Equivalence | None:
    bias_shift = abs(k - 1.0) <= RTOL
    if rule == "softmax" and not bias_shift:
        return None
    k = 1.0 if bias_shift else k
    kind = BIAS_SHIFT if bias_shift else POSITIVE_RESCALE
    return Equivalence(kind, k, float(shift_of(k)), family)


def _linear(
    rule: str,
    function: Mapping[str, Any] | None,
    parent: Mapping[str, Any],
    current: Mapping[str, Any],
) -> Equivalence | None:
    if all(_same(parent.get(n), current.get(n)) for n in HEAD_TENSORS):
        return None
    try:
        before, after = fold(parent), fold(current)
    except ScoringError:
        return None
    if before.matrix.shape != after.matrix.shape:
        return None
    if before.has_query and not _close(after.matrix[:, 1], before.matrix[:, 1]):
        return None
    k = _scale_of(before.matrix[:, 0], after.matrix[:, 0])
    if k is None:
        return None
    return _result(rule, k, lambda k: float(after.offset[0]) - k * float(before.offset[0]))


def _mlp(
    rule: str,
    function: Mapping[str, Any] | None,
    parent: Mapping[str, Any],
    current: Mapping[str, Any],
) -> Equivalence | None:
    """Only the output layer changed, its weight by a positive factor: the logit is affine."""
    if function is None:
        return None
    weight, bias = kinds.output_layer(function)
    names = kinds.head_tensor_names(function, {*parent, *current})
    rest = [n for n in names if n not in (weight, bias)]
    if not all(_same(parent.get(n), current.get(n)) for n in rest):
        return None
    if _same(parent.get(weight), current.get(weight)) and _same(
        parent.get(bias), current.get(bias)
    ):
        return None
    if any(x.get(n) is None for x in (parent, current) for n in (weight, bias)):
        return None
    w0 = np.asarray(parent[weight], dtype=np.float64).reshape(-1)
    w1 = np.asarray(current[weight], dtype=np.float64).reshape(-1)
    b0 = np.asarray(parent[bias], dtype=np.float64).reshape(-1)
    b1 = np.asarray(current[bias], dtype=np.float64).reshape(-1)
    if w0.shape != w1.shape or b0.size != 1 or b1.size != 1:
        return None
    k = _scale_of(w0, w1)
    if k is None:
        return None
    return _result(rule, k, lambda k: float(b1[0]) - k * float(b0[0]), "mlp")


#: Scorer family -> its equivalence test (034 IC-1: keyed by ``kinds.SCORED_FAMILIES``).
AFFINE: dict[str, Any] = {"linear": _linear, "mlp": _mlp}
assert set(AFFINE) == set(kinds.SCORED_FAMILIES), "AFFINE must cover kinds.SCORED_FAMILIES"


def affine_to_parent(
    rule: str,
    parent: Mapping[str, Any],
    current: Mapping[str, Any],
    function: Mapping[str, Any] | None = None,
) -> Equivalence | None:
    """The equivalence when ``current``'s row scores are a positive affine map of ``parent``'s
    under ``rule``; ``None`` when they are not, when the two heads are identical (no change), or
    when the head is not a probe the worker scores. ``function`` names the head's kind; without
    it the head is a linear probe (the callers before feature 034)."""
    family = "linear" if function is None else kinds.family(function)
    test = AFFINE.get(str(family))
    if test is None:
        return None
    result: Equivalence | None = test(rule, function, parent, current)
    return result


def for_bundle(
    manifest: Mapping[str, Any], parent: Mapping[str, Any], current: Mapping[str, Any]
) -> Equivalence | None:
    """:func:`affine_to_parent` at the bundle's own rule, or ``None`` for a bundle whose function
    is not a probe head the worker scores (an SAE bundle is not judged this way)."""
    function = manifest.get("function") or {}
    if not kinds.is_scored_probe(function):
        return None
    return affine_to_parent(kinds.rule_of(function), parent, current, function)


#: Per scorer family, a bias shift in words (034-B, closing 034-M's debt D41: an MLP head's
#: shift is its output layer's bias). The linear words are those every recorded run was told.
BIAS_SHIFT_WORDS: dict[str, str] = {
    "linear": "a uniform shift of the bias",
    "mlp": "a uniform shift of the output layer's bias",
}
assert set(BIAS_SHIFT_WORDS) == set(AFFINE), "BIAS_SHIFT_WORDS must cover AFFINE's families"


def describe(eq: Equivalence) -> str:
    """The change in words, for the submit warning."""
    if eq.kind == BIAS_SHIFT:
        return BIAS_SHIFT_WORDS[eq.family]
    return f"a positive rescale of the scores (x{eq.scale:.4g}) and a uniform shift"
