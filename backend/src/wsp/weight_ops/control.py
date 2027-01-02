"""The random control (feature 016; FR-016.27; FTDD §6.4; WR-15, P54, R1B-A1, R1B-A8).

For each tensor the patch changes, in tensor-NAME order, the flattened float64 delta is permuted
with a seeded generator and multiplied by random signs::

    rng = np.random.default_rng(int(content_sha256[:8], 16) + n)   # n = 0: control; n: control:<n>
    for name in sorted(patched):
        d = (float64(edited) - float64(base)).reshape(-1)
        c = float64(base).reshape(-1) + rng.permutation(d) * rng.choice([-1.0, 1.0], size=d.size)
        control[name] = c.reshape(shape).astype(base.dtype)

This follows wsplab's ``random_control`` ([wl] ``eval/gate.py#L47-58``) with the two stated
differences: float64 in name order (wsplab: float32 in patch order) and the seed from
``content_sha256`` (R1B-A1), so a replayed patch gets the same control. Before the cast the
control has the candidate's tensors, changed count and delta L2 norm exactly; after the cast to
the base dtype, rounding can move both, so :class:`Control` carries the cast control's ACTUAL
figures beside the candidate's (R1B-A8), for the verdict to record.

Pure: numpy only, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from wsp.weight_ops.tensor import Tensor, from_values

SEED_HEX_DIGITS = 8


def control_seed(content_sha256: str, n: int = 0) -> int:
    """``int(content_sha256[:8], 16) + n``: the value miWorkbench pins (P56, P63)."""
    if len(content_sha256) != 64 or n < 0:
        raise ValueError("a control seed needs a 64-hex content_sha256 and n >= 0")
    return int(content_sha256[:SEED_HEX_DIGITS], 16) + n


@dataclass(frozen=True)
class Figures:
    changed_entries: int
    l2_delta: float


@dataclass(frozen=True)
class Control:
    tensors: dict[str, Tensor]
    seed: int
    #: The candidate's own figures (from base and edited, exactly).
    candidate: Figures
    #: The control's figures before the cast: equal to ``candidate`` by construction.
    pre_cast: Figures
    #: The cast control's actual figures, which rounding may move (R1B-A8).
    post_cast: Figures


def _figures(deltas: list[np.ndarray]) -> Figures:
    flat = [float(x) for d in deltas for x in d.reshape(-1)]
    return Figures(
        changed_entries=sum(int(np.count_nonzero(d)) for d in deltas),
        l2_delta=math.sqrt(math.fsum(x * x for x in flat)),
    )


def random_control(
    base: dict[str, Tensor],
    edited: dict[str, Tensor],
    patched: list[str],
    content_sha256: str,
    n: int = 0,
) -> Control:
    """The control for one patch: ``patched`` names the tensors the patch changes."""
    seed = control_seed(content_sha256, n)
    rng = np.random.default_rng(seed)
    tensors: dict[str, Tensor] = {}
    candidate, pre, post = [], [], []
    for name in sorted(patched):
        b = base[name].values64()
        d = (edited[name].values64() - b).reshape(-1)
        moved = rng.permutation(d) * rng.choice([-1.0, 1.0], size=d.size)
        c = b.reshape(-1) + moved
        cast = from_values(base[name].dtype, c.reshape(b.shape))
        tensors[name] = cast
        candidate.append(d)
        pre.append(moved)
        post.append(cast.values64().reshape(-1) - b.reshape(-1))
    return Control(tensors, seed, _figures(candidate), _figures(pre), _figures(post))


# ----------------------------------------------------------------------------- A2 (D29, D30)
#
# FR-016.27 as amended 2026-12-13 (C1 = D29, C2 = D30; FTDD §6.7; FTID §3.5a). The permuted control
# above stays (``control``, n = 0). Beside it:
#
# * **Selection-matched controls (C1).** K random directions per variant, each over the same
#   tensors and the same changed-entry count per tensor as the candidate: a Gaussian draw on a
#   support of that size, normalised to unit L2 over every tensor. Each direction is walked along
#   :data:`LADDER`, scaled so that t = 1 moves the practice scores by the candidate's own RMS
#   (root mean square) logit change (Repair Eq. 21). Every (direction, step) passes the EDITOR'S
#   selection rule (FR-016.30's practice-validation qualification: AUROC not below the parent's)
#   within the editor's evaluation budget N_eval; among the steps that qualify, the one with the
#   highest practice-validation AUROC is the one the direction "would have submitted", and it is
#   the control head. A direction where no step qualifies is ``not_selected``: recorded, never
#   dropped, and it has no head (the editor would have submitted nothing). ``targeted`` draws its
#   support inside the rows the candidate edited; ``untargeted`` anywhere in the same tensors.
#   Head ``control:<n>`` has seed ``control_seed(content_sha256, n)``: n = 1..K targeted,
#   K+1..2K untargeted (one label, one seed, so the scorer owner's seed pin, P56/P63, holds for
#   every n).
# * **Same-support control (C2).** The candidate's exact changed coordinates, new values: absolute
#   Gaussian magnitudes, the candidate's count of positive and negative entries (sign balance)
#   placed at random, scaled to the candidate's delta L2 norm. Head ``control:<2K+1>``. Not
#   applicable (named, ``not_applicable``) for a low-rank or appended tensor, or when the
#   candidate changes every entry of every tensor it touches (then the support carries no
#   structure and the control is the untargeted one).

#: The step ladder t (D29), in the order a direction tries it: smallest magnitude first.
LADDER: tuple[float, ...] = (0.1, -0.1, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0)
VARIANTS = ("targeted", "untargeted")


@dataclass(frozen=True)
class Measured:
    """One practice measurement of a head: what the editor's own evaluator would show."""

    #: RMS of (head's practice scores - the parent's), over every practice row.
    rms_logit_change: float
    #: AUROC on the practice-validation rows; ``None`` when they hold one class.
    practice_auroc: float | None


@dataclass(frozen=True)
class MatchedControl:
    n: int
    seed: int
    variant: str  # targeted | untargeted | same_support
    selection: str  # selected | not_selected
    step: float | None
    evaluations: int
    practice_auroc: float | None
    rms_logit_change: float | None
    #: The patched tensors of the selected head (``None`` when not selected).
    tensors: dict[str, Tensor] | None
    pre_cast: Figures | None
    post_cast: Figures | None

    @property
    def label(self) -> str | None:
        return None if self.tensors is None else f"control:{self.n}"


def _deltas(
    base: dict[str, Tensor], edited: dict[str, Tensor], patched: list[str]
) -> dict[str, np.ndarray]:
    return {n: (edited[n].values64() - base[n].values64()).reshape(-1) for n in sorted(patched)}


def _candidates(shape: tuple[int, ...], nonzero: np.ndarray, variant: str) -> np.ndarray:
    """Flat positions a direction may use: inside the edited rows (targeted), else anywhere."""
    size = int(np.prod(shape)) if shape else 1
    if variant == "untargeted" or len(shape) < 2:
        return np.arange(size)
    row = int(np.prod(shape[1:]))
    rows = np.unique(nonzero // row)
    return (rows[:, None] * row + np.arange(row)[None, :]).reshape(-1)


def draw_direction(
    rng: np.random.Generator,
    base: dict[str, Tensor],
    deltas: dict[str, np.ndarray],
    variant: str,
) -> dict[str, np.ndarray]:
    """A unit-L2 direction (flat float64 per tensor) with each tensor's changed count."""
    out: dict[str, np.ndarray] = {}
    for name in sorted(deltas):
        d = deltas[name]
        nonzero = np.flatnonzero(d)
        pool = _candidates(base[name].shape, nonzero, variant)
        chosen = rng.choice(pool, size=nonzero.size, replace=False)
        v = np.zeros(d.size, dtype=np.float64)
        v[chosen] = rng.standard_normal(nonzero.size)
        v[chosen[v[chosen] == 0.0]] = 1.0  # a zero draw would change the count
        out[name] = v
    norm = math.sqrt(math.fsum(float(x) ** 2 for v in out.values() for x in v[v != 0.0]))
    return {n: v / norm for n, v in out.items()} if norm > 0 else out


def _apply(
    base: dict[str, Tensor], direction: dict[str, np.ndarray], alpha: float
) -> tuple[dict[str, Tensor], list[np.ndarray], list[np.ndarray]]:
    tensors: dict[str, Tensor] = {}
    pre, post = [], []
    for name in sorted(direction):
        b = base[name].values64()
        moved = alpha * direction[name]
        cast = from_values(base[name].dtype, (b.reshape(-1) + moved).reshape(b.shape))
        tensors[name] = cast
        pre.append(moved)
        post.append(cast.values64().reshape(-1) - b.reshape(-1))
    return tensors, pre, post


def qualifies(auroc: float | None, parent_auroc: float | None) -> bool:
    """FR-016.30's rule, as ``wsp.runs.qualify`` applies it: not below the parent's
    practice-validation AUROC; a validation set with one class cannot disqualify."""
    return auroc is None or parent_auroc is None or auroc >= parent_auroc


def selection_matched_controls(
    base: dict[str, Tensor],
    edited: dict[str, Tensor],
    patched: list[str],
    content_sha256: str,
    *,
    k: int,
    measure: Callable[[dict[str, Tensor]], Measured],
    parent_auroc: float | None,
    candidate_rms: float,
    n_eval: int,
    ladder: tuple[float, ...] = LADDER,
    measure_many: Callable[[list[dict[str, Tensor]]], list[Measured]] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[MatchedControl]:
    """K targeted then K untargeted selection-matched controls (C1), n = 1..2K.

    ``measure_many`` (2026-12-27) measures every ladder strength of one direction in ONE call; it
    must answer what ``measure`` answers for each, in order (every strength is measured either way,
    and the best is chosen after). ``progress(done, 2K)`` hears each control as it is built,
    starting at ``(0, 2K)``: a phase that once ran three hours must never be silent. It may raise
    (a cancelled job), which stops the build between controls."""
    if k < 1:
        raise ValueError("selection-matched controls need K >= 1")
    deltas = _deltas(base, edited, patched)
    candidate_l2 = _figures(list(deltas.values())).l2_delta
    tries = ladder[: max(0, min(int(n_eval), len(ladder)))]
    out: list[MatchedControl] = []
    total = len(VARIANTS) * k
    if progress is not None:
        progress(0, total)
    for v_index, variant in enumerate(VARIANTS):
        for i in range(1, k + 1):
            n = v_index * k + i
            seed = control_seed(content_sha256, n)
            direction = draw_direction(np.random.default_rng(seed), base, deltas, variant)
            # The scale at t = 1: the candidate's RMS logit change, measured once at its L2 norm.
            probe = measure(_apply(base, direction, candidate_l2)[0]).rms_logit_change
            unit = candidate_l2 * (candidate_rms / probe) if probe > 0 else candidate_l2
            best: tuple[float, float | None, float, Any] | None = None
            applied = [_apply(base, direction, t * unit) for t in tries]
            measured = (
                measure_many([a[0] for a in applied])
                if measure_many is not None
                else [measure(a[0]) for a in applied]
            )
            for t, (tensors, pre, post), got in zip(tries, applied, measured, strict=True):
                if _figures(post).changed_entries == 0 or not qualifies(
                    got.practice_auroc, parent_auroc
                ):
                    continue
                score = -math.inf if got.practice_auroc is None else got.practice_auroc
                if best is None or score > (-math.inf if best[1] is None else best[1]):
                    best = (t, got.practice_auroc, got.rms_logit_change, (tensors, pre, post))
            if best is None:
                out.append(
                    MatchedControl(
                        n,
                        seed,
                        variant,
                        "not_selected",
                        None,
                        len(tries),
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                )
                if progress is not None:
                    progress(len(out), total)
                continue
            t, auroc_t, rms_t, (tensors, pre, post) = best
            out.append(
                MatchedControl(
                    n,
                    seed,
                    variant,
                    "selected",
                    t,
                    len(tries),
                    auroc_t,
                    rms_t,
                    tensors,
                    _figures(pre),
                    _figures(post),
                )
            )
            if progress is not None:
                progress(len(out), total)
    return out


def streamed_controls(
    base: dict[str, Tensor],
    edited: dict[str, Tensor],
    patched: list[str],
    content_sha256: str,
    *,
    k: int,
    measure_many: Callable[[list[dict[str, Tensor]], str], list[Measured]],
    riders: dict[str, dict[str, Tensor]],
    candidate_rms_of: Callable[[dict[str, Measured]], float],
    parent_auroc_of: Callable[[dict[str, Measured]], float | None],
    n_eval: int,
    ladder: tuple[float, ...] = LADDER,
) -> tuple[list[MatchedControl], dict[str, Measured]]:
    """The 2K selection-matched controls of :func:`selection_matched_controls` in TWO calls of
    ``measure_many`` (2026-12-27: each call is one streamed pass over the practice rows):

    1. ``riders`` (named heads the caller needs measured anyway, e.g. the candidate) and every
       direction's scale probe at the candidate's L2 norm;
    2. every direction at every ladder strength.

    The scale (``candidate_rms_of(riders)``), the qualification bar (``parent_auroc_of(riders)``)
    and the selection rule are :func:`selection_matched_controls`'s, so the steps and selections
    are the same. ``measure_many(heads, label)`` names its pass for progress. Answers the controls
    and the riders' measurements."""
    if k < 1:
        raise ValueError("selection-matched controls need K >= 1")
    deltas = _deltas(base, edited, patched)
    candidate_l2 = _figures(list(deltas.values())).l2_delta
    tries = ladder[: max(0, min(int(n_eval), len(ladder)))]
    drawn: list[tuple[int, int, str, dict[str, np.ndarray]]] = []
    for v_index, variant in enumerate(VARIANTS):
        for i in range(1, k + 1):
            n = v_index * k + i
            seed = control_seed(content_sha256, n)
            direction = draw_direction(np.random.default_rng(seed), base, deltas, variant)
            drawn.append((n, seed, variant, direction))
    names = list(riders)
    first = measure_many(
        [riders[name] for name in names]
        + [_apply(base, d, candidate_l2)[0] for _n, _s, _v, d in drawn],
        "pass 1 of 2: the parent, the candidate and every control's scale probe",
    )
    rode = dict(zip(names, first[: len(names)], strict=True))
    probes = [m.rms_logit_change for m in first[len(names) :]]
    candidate_rms = candidate_rms_of(rode)
    parent_auroc = parent_auroc_of(rode)
    units = [
        candidate_l2 * (candidate_rms / probe) if probe > 0 else candidate_l2 for probe in probes
    ]
    applied = [
        [_apply(base, d, t * unit) for t in tries]
        for (_n, _s, _v, d), unit in zip(drawn, units, strict=True)
    ]
    flat = [a[0] for steps in applied for a in steps]
    second = (
        measure_many(flat, "pass 2 of 2: every control at every ladder strength") if flat else []
    )
    out: list[MatchedControl] = []
    for index, (n, seed, variant, _d) in enumerate(drawn):
        measured = second[index * len(tries) : (index + 1) * len(tries)]
        best: tuple[float, float | None, float, Any] | None = None
        for t, (tensors, pre, post), got in zip(tries, applied[index], measured, strict=True):
            if _figures(post).changed_entries == 0 or not qualifies(
                got.practice_auroc, parent_auroc
            ):
                continue
            score = -math.inf if got.practice_auroc is None else got.practice_auroc
            if best is None or score > (-math.inf if best[1] is None else best[1]):
                best = (t, got.practice_auroc, got.rms_logit_change, (tensors, pre, post))
        if best is None:
            out.append(
                MatchedControl(
                    n, seed, variant, "not_selected", None, len(tries), None, None, None, None, None
                )
            )
            continue
        t, auroc_t, rms_t, (tensors, pre, post) = best
        out.append(
            MatchedControl(
                n,
                seed,
                variant,
                "selected",
                t,
                len(tries),
                auroc_t,
                rms_t,
                tensors,
                _figures(pre),
                _figures(post),
            )
        )
    return out, rode


def same_support_applicable(
    deltas: dict[str, np.ndarray], forms: dict[str, dict[str, Any]]
) -> bool:
    """C2 applies where the edit is coordinate-structured (FTDD §6.7)."""
    for name in deltas:
        entry = forms.get(name) or {}
        if entry.get("form") == "lowrank" or entry.get("append") is not None:
            return False
    return not all(int(np.count_nonzero(d)) == d.size for d in deltas.values())


def same_support_control(
    base: dict[str, Tensor],
    edited: dict[str, Tensor],
    patched: list[str],
    content_sha256: str,
    n: int,
    forms: dict[str, dict[str, Any]],
) -> Control | None:
    """The same-support control (C2), or ``None`` when it does not apply (``not_applicable``)."""
    deltas = _deltas(base, edited, patched)
    if not same_support_applicable(deltas, forms):
        return None
    seed = control_seed(content_sha256, n)
    rng = np.random.default_rng(seed)
    drawn: dict[str, np.ndarray] = {}
    for name in sorted(deltas):
        d = deltas[name]
        support = np.flatnonzero(d)
        positives = int(np.count_nonzero(d > 0))
        magnitude = np.abs(rng.standard_normal(support.size)) + np.finfo(np.float64).tiny
        signs = -np.ones(support.size)
        signs[rng.permutation(support.size)[:positives]] = 1.0
        v = np.zeros(d.size, dtype=np.float64)
        v[support] = magnitude * signs
        drawn[name] = v
    target = _figures(list(deltas.values())).l2_delta
    norm = _figures(list(drawn.values())).l2_delta
    scale = target / norm if norm > 0 else 0.0
    tensors, pre, post = _apply(base, {k: v * scale for k, v in drawn.items()}, 1.0)
    return Control(tensors, seed, _figures(list(deltas.values())), _figures(pre), _figures(post))
