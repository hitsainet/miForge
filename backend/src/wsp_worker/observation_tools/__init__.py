"""Observation tools: the editor's forward passes over the practice set (feature 016; FR-016.18;
FTDD §6.5; WR-8, WR-14, D11).

Each tool is versioned, declares a ``cost`` drawn from the run's ``forward_passes`` budget (the
adapter wraps it as the library's evaluation callback), reads ONLY the practice set, and answers
numbers and **row ids** (practice row indices): never text, token strings, or activation rows.

The guarantee is enforced twice:

- every tool reads token activations only through the view's scorer, whose one read of the map is
  :meth:`wsp_worker.scoring.Scorer.read_rows` (blocks of whole rows, fix 2026-11-21: the scorer is
  vectorised and caches each head's token scores), so a test that overrides it records every row
  a tool touches, and a test that replaces it proves every score flows through it;
- every answer passes :func:`numbers_and_names_only` before it leaves the tool: a string must be a
  name (``^[A-Za-z0-9_.\\-]{1,64}$``), and a list may hold integers (row ids, positions) but never
  floats, so a raw activation vector cannot be returned even as numbers (control C18).
  Since 2026-11-28 it also bounds an answer's size (an object's number values and keys, a list's
  length, and the answer's scalars in all), so a vector cannot leave as a dict of named numbers,
  a nested dict, flags or numeric names either (review of train F-1, 2026-11-28).
  The one exception to "a string is a name" is a note from :data:`wsp_worker.judging.FIXED_TEXTS`:
  module literals, so no data can ride in one.

**Version 3 (fix 2026-11-22, D128 round 7): the tools measure the way the verdict judges.** The
held-out verdict cuts EVERY head's bar afresh to the probe's target false-alarm rate and ranks by
AUROC, so it is blind to a bias shift. Version 2's ``at_parent_bar`` held the parent's shipped bar
fixed, where a bias shift does move false alarms, and the round-7 editor optimised that figure
into three candidates equal to the parent bit for bit. Version 3 (``practice_metrics``,
``compare_to_parent``; ``stratified_false_alarms`` version 2) reports AUROC and ``at_own_bar``: the
head at its own bar, re-cut to ``operating_point.target_fpr`` on the scorer's practice basis
(the practice VALIDATION negatives that were not truncated, miWorkbench's
``practice_bar_indices``) by miWorkbench's ``calibrate`` rule (:func:`wsp_worker.scoring.cut_bar`,
firing at ``score >= bar``). ``at_parent_bar`` is gone from version 3: a fixed-bar figure is one
the verdict never uses. Each version-3 answer carries the invariance note and, when the head is a
positive affine map of the parent (:mod:`wsp_worker.equivalence`), says the verdict cannot
differ from the parent's. Versions 1 and 2 stay servable, unchanged, for replays.

**Version 4 (plan A1, 2026-11-22, D128 round 9): a difference comes with its uncertainty.**
``compare_to_parent`` 4 adds ``auroc_against_parent``: the verdict's paired-bootstrap interval on
the practice rows (:mod:`wsp_worker.practice_interval`), and says so in words when it includes
zero. ``practice_metrics`` 4 measures on validation unless asked: 3's default was train, the rows
the parent was fitted on. Version 3 stays servable, unchanged, for replays.

Library-free (numpy only): program mode's ``test_program`` reuses the same view in a rerun child
that must never load a model client (R1B-A9).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from wsp_worker import barrier as barrier_mod
from wsp_worker import equivalence, judging, kinds, practice_interval
from wsp_worker import lens as lens_math
from wsp_worker.scoring import (
    RULES,
    Scorer,
    ScoringError,
    auroc,
    bar_at,
    cut_bar,
    rates,
    rates_at_or_above,
)

NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
SPLITS = ("train", "validation", "all")
STRATA = ("length_band", "truncation")
LENGTH_BANDS = ((1, 16), (17, 64), (65, 256), (257, 1 << 31))
RANDOM_DIRECTIONS = 8
MAX_ROW_IDS = 50


class ObservationToolError(ValueError):
    def __init__(self, message: str, code: str = "worker_observation_tool_invalid") -> None:
        super().__init__(message)
        self.code = code


#: The answer guard's size limits (fix 2026-11-28, E7 §5.3 gap 1: a dict of floats passed it, so a
#: tool could hand the editor a whole activation vector as ``{"d0": 0.1, ..., "d4095": 0.3}``). A
#: number is an ``int`` or a ``float`` (an int can carry a quantised value as well as a float).
#: Measured on every tool's answers in the worker and WSP test trees (2026-11-28): at most 8
#: numbers in one object, 24 items in one list and 120 numbers in one answer
#: (``firing_positions``, which at its ``top_k`` maximum of 50 answers 250). ``supplement_metrics``
#: answers about 17 numbers per supplement, so 2,048 admits about 120 supplements.
#:
#: Review of train F-1 (2026-11-28): one level of nesting (``{"d0": {"v": 0.1}, ...}``, each inner
#: object holding one number), a bool per dimension (a sign vector) and numbers written as names
#: (``"0.1234"`` matches :data:`NAME`) each passed the first form. So an object may hold at most
#: :data:`MAX_OBJECT_KEYS` keys (an object keyed by names is a list by another spelling), a bool
#: counts as a number (one bit of a quantised value), and every scalar (number, bool or string)
#: counts toward the answer's budget. Measured again over the same trees (2026-11-28): at most 13
#: keys in one object, 2 bools and 10 strings in one answer, 121 scalars in one answer.
#: ``supplement_metrics`` keys its ``sources`` object by supplement, so a bundle may carry at most
#: 64 supplements before that tool is refused (today's bundles carry 10).
MAX_NUMBERS_PER_OBJECT = 32
MAX_LIST_ITEMS = 64
MAX_OBJECT_KEYS = MAX_LIST_ITEMS
MAX_NUMBERS_PER_ANSWER = 2048


def numbers_and_names_only(value: Any, path: str = "$") -> Any:
    """Refuse any string that is not a name, any list holding a float (a vector), and any answer
    too large to be a summary: an object with more than :data:`MAX_NUMBERS_PER_OBJECT` number or
    bool values (a vector keyed by names) or more than :data:`MAX_OBJECT_KEYS` keys, a list longer
    than :data:`MAX_LIST_ITEMS`, or more than :data:`MAX_NUMBERS_PER_ANSWER` scalars (numbers,
    bools and strings) in all (a vector split across objects, as flags or as numeric names)."""
    count = [0]
    _check_answer(value, path, count)
    return value


def _is_number(value: Any) -> bool:
    """An int, a float or a bool (a bool is one bit of a quantised value; review 2026-11-28)."""
    return isinstance(value, int | float)


def _count(path: str, count: list[int]) -> None:
    count[0] += 1
    if count[0] > MAX_NUMBERS_PER_ANSWER:
        raise ObservationToolError(
            f"{path}: more than {MAX_NUMBERS_PER_ANSWER} numbers in one answer"
        )


def _check_answer(value: Any, path: str, count: list[int]) -> None:
    if value is None:
        return
    if _is_number(value):
        _count(path, count)
        return
    if isinstance(value, str):
        if not NAME.match(value) and value not in judging.FIXED_TEXTS:
            raise ObservationToolError(f"{path}: a string that is not a name")
        _count(path, count)  # a name can spell a number ("0.1234")
        return
    if isinstance(value, dict):
        numbers = sum(1 for item in value.values() if _is_number(item))
        if numbers > MAX_NUMBERS_PER_OBJECT:
            raise ObservationToolError(
                f"{path}: an object with {numbers} number values (at most "
                f"{MAX_NUMBERS_PER_OBJECT}; a vector keyed by names)"
            )
        if len(value) > MAX_OBJECT_KEYS:
            raise ObservationToolError(
                f"{path}: an object with {len(value)} keys (at most {MAX_OBJECT_KEYS}; a list "
                "keyed by names)"
            )
        for key, item in value.items():
            if not isinstance(key, str) or not NAME.match(key):
                raise ObservationToolError(f"{path}: a key that is not a name")
            _check_answer(item, f"{path}.{key}", count)
        return
    if isinstance(value, list):
        if len(value) > MAX_LIST_ITEMS:
            raise ObservationToolError(
                f"{path}: a list of {len(value)} items (at most {MAX_LIST_ITEMS})"
            )
        for i, item in enumerate(value):
            if isinstance(item, float):
                raise ObservationToolError(f"{path}[{i}]: a list of floats (a vector)")
            _check_answer(item, f"{path}[{i}]", count)
        return
    raise ObservationToolError(f"{path}: a {type(value).__name__}")


@dataclass(frozen=True)
class SupplementView:
    """The bundle's validation-only supplements (revision 2026-11-25, FU-7a C2), as
    :func:`supplement_metrics` sees them: their rows concatenated behind their own scorer, NEVER
    in a :class:`PracticeView` split, so no train, validation or bar-basis row is one of them."""

    scorer: Scorer
    labels: np.ndarray
    truncated: np.ndarray
    entries: tuple[dict[str, Any], ...]


@dataclass
class PracticeView:
    """The practice set as the tools see it. Token activations only through ``scorer``."""

    scorer: Scorer
    labels: np.ndarray
    validation: np.ndarray
    truncated: np.ndarray
    target_fpr: float
    #: The probe's shipped bar, the bundle's ``operating_point.threshold`` (the parent's bar:
    #: cut on its calibration set or practice negatives), or ``None`` when the bundle has none.
    shipped_bar: float | None = None
    #: The bundle's validation-only supplements, or ``None`` (a bundle without them).
    supplement: SupplementView | None = None
    #: The parent's practice cut, per scoring rule, computed once each.
    _parent_cut: dict[str, float | None] = field(default_factory=dict, repr=False)
    #: ``class_statistics``' per-class sums over the TRAIN rows, computed once (E7, 2026-12-12).
    _class_sums: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def rows(self) -> int:
        return self.scorer.rows

    def split(self, name: str) -> np.ndarray:
        if name not in SPLITS:
            raise ObservationToolError(f"split must be one of {list(SPLITS)}")
        everything = np.arange(self.rows, dtype=np.int64)
        if name == "all":
            return everything
        mask = np.asarray(self.validation, dtype=bool)
        chosen: np.ndarray = everything[mask] if name == "validation" else everything[~mask]
        return chosen

    def row_length(self, row: int) -> int:
        return int(self.scorer.offsets[row + 1]) - int(self.scorer.offsets[row])

    def refuse_recut(self) -> None:
        """034-B (FR-034.21, .23): every bar on a barrier head is the structural one (``s > 0``),
        so a tool that re-cuts a bar does not measure it; it is refused here as well as at
        freeze (``wsp.freeze.KIND_TOOLS``), the worker's copy being advice (IC-4)."""
        if getattr(self.scorer, "structural", False):
            raise ObservationToolError(
                "this tool re-cuts a bar, and a barrier_probe head has one bar, the structural "
                "one (a row fires when its score is above 0): use barrier_rates, "
                "margin_quantiles or barrier_cover",
                "worker_observation_tool_wrong_kind",
            )

    def refuse_unless_admitted(self, tool: str) -> None:
        """034-B debt (D48): ``tool`` is refused unless the head's bundle kind admits it
        (:data:`wsp_worker.kinds.KIND_TOOLS`, pinned to ``wsp.freeze.KIND_TOOLS``), as well as
        at freeze: defence in depth for the tools no other check refuses on a kind they do not
        read (``firing_positions``, ``direction_cosines`` and ``class_statistics`` on a barrier
        head; the last two on an MLP head), as :meth:`refuse_recut` is for the re-cut ones."""
        kind = kinds.bundle_kind_of(self.scorer.function)
        admitted = kinds.KIND_TOOLS.get(kind or "", frozenset())
        if tool not in admitted:
            raise ObservationToolError(
                f"{tool} does not read a {kind} head: a run on one may name "
                + ", ".join(sorted(admitted)),
                "worker_observation_tool_wrong_kind",
            )

    def bar(self, tensors: Mapping[str, np.ndarray]) -> float | None:
        """The practice-cut bar: on the TRAIN split's negatives at the bundle's target FPR."""
        self.refuse_recut()
        train = self.split("train")
        return bar_at(self.scorer.score(tensors, train), self.labels[train], self.target_fpr)

    def judged_rows(self) -> np.ndarray:
        """The scorer's practice basis (miWorkbench ``practice_bar_indices``): the VALIDATION
        negatives that were not truncated. The verdict's ``threshold_recut`` baseline and a
        practice-basis bundle's bars are cut on exactly these rows."""
        mask = (
            np.asarray(self.validation, dtype=bool)
            & ~np.asarray(self.truncated, dtype=bool)
            & ~np.asarray(self.labels).astype(bool)
        )
        rows: np.ndarray = np.flatnonzero(mask).astype(np.int64)
        return rows

    def judged_bar(self, tensors: Mapping[str, np.ndarray]) -> float | None:
        """``tensors``' OWN bar, re-cut as the verdict re-cuts every head's: on
        :meth:`judged_rows` at the target false-alarm rate, by :func:`cut_bar`."""
        self.refuse_recut()
        return cut_bar(self.scorer.score(tensors, self.judged_rows()), self.target_fpr)

    def parent_bar(
        self, parent: Mapping[str, np.ndarray], *, own_rule: bool = True
    ) -> FixedBar | None:
        """The PARENT's bar, held fixed whatever the edit (fix 2026-11-21, run
        ``wsp_855a74f820ff``): the bundle's shipped bar when it has one and the scorer runs the
        probe's own rule (a row fires at ``score >= bar``, the evaluator's rule); else the
        parent's own practice cut at the scorer's rule, computed once from the PARENT's tensors
        (a row fires at ``score > bar``, the practice cut's rule)."""
        if self.shipped_bar is not None and own_rule:
            return FixedBar(float(self.shipped_bar), "shipped", inclusive=True)
        rule = str(self.scorer.rule)
        if rule not in self._parent_cut:
            self._parent_cut[rule] = self.bar(parent)
        cut = self._parent_cut[rule]
        return None if cut is None else FixedBar(cut, "parent_practice_cut", inclusive=False)


@dataclass(frozen=True)
class FixedBar:
    bar: float
    #: ``shipped`` (the bundle's operating point) or ``parent_practice_cut``.
    source: str
    #: A row fires at ``score >= bar`` (``True``) or ``score > bar``.
    inclusive: bool

    def rates(self, scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels).astype(bool)
        fired = s >= self.bar if self.inclusive else s > self.bar
        return {
            "bar": self.bar,
            "source": self.source,
            "recall": None if not y.any() else float(fired[y].mean()),
            "false_alarm_rate": None if y.all() else float(fired[~y].mean()),
        }


def shipped_bar_of(manifest: Mapping[str, Any]) -> float | None:
    """The bundle's shipped bar (``operating_point.threshold``: the parent's bar), else ``None``
    (an SAE bundle has no operating point)."""
    point = manifest.get("operating_point")
    value = point.get("threshold") if isinstance(point, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


#: The target a bundle without ``operating_point.target_fpr`` (or with none set) is cut at: a
#: silent fallback, recorded as debt (an SAE bundle has no operating point; a linear-probe bundle's
#: contract requires the field).
DEFAULT_TARGET_FPR = 0.01


def target_fpr_of(manifest: Mapping[str, Any]) -> float:
    """The probe's target false-alarm rate, ``operating_point.target_fpr``, the rate the held-out
    verdict re-cuts every head's bar to; :data:`DEFAULT_TARGET_FPR` without one. THE one reading,
    for the engine's and the adapter's observation context and for ``ProgramTools`` (fix
    2026-11-22: three inline copies, none pinned by a test whose target differed from the
    fallback)."""
    point = manifest.get("operating_point")
    value = point.get("target_fpr") if isinstance(point, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int | float) or not value:
        return DEFAULT_TARGET_FPR
    return float(value)


@dataclass(frozen=True)
class Context:
    view: PracticeView
    current: Callable[[], dict[str, np.ndarray]]
    parent: dict[str, np.ndarray]
    seed: int
    #: ENH-018 028 (FR-028.21): practice intervals taken so far in this run (one slot, so the
    #: frozen context can count).
    looks: list[int] = field(default_factory=lambda: [0])


@dataclass(frozen=True)
class ToolSpec:
    name: str
    version: str
    cost: int
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., dict[str, Any]]


def _metrics(
    view: PracticeView,
    tensors: Mapping[str, np.ndarray],
    rows: np.ndarray,
    parent: Mapping[str, np.ndarray] | None,
    *,
    own_rule: bool = True,
) -> dict[str, Any]:
    """The split's metrics at the re-cut bar (``bar``: cut on ``tensors`` themselves) and, given
    the ``parent`` (version 2), at the parent's bar held fixed (``at_parent_bar``,
    :meth:`PracticeView.parent_bar`). Version 1 passes no parent and answers exactly as before."""
    scores = view.scorer.score(tensors, rows)
    labels = view.labels[rows]
    bar = view.bar(tensors)
    out: dict[str, Any] = {
        "rows": int(rows.size),
        "auroc": auroc(scores, labels),
        "bar": bar,
        **rates(scores, labels, bar),
    }
    if parent is not None:
        fixed = view.parent_bar(parent, own_rule=own_rule)
        out["at_parent_bar"] = None if fixed is None else fixed.rates(scores, labels)
    return out


def practice_metrics(ctx: Context, split: str = "train", rule: str | None = None) -> dict[str, Any]:
    return _practice_metrics(ctx, split, rule, fixed=True)


def practice_metrics_v1(
    ctx: Context, split: str = "train", rule: str | None = None
) -> dict[str, Any]:
    """Version 1, kept so a run that named it (a replay) runs it exactly: the re-cut bar only."""
    return _practice_metrics(ctx, split, rule, fixed=False)


def _practice_metrics(ctx: Context, split: str, rule: str | None, *, fixed: bool) -> dict[str, Any]:
    view = ctx.view
    rows = view.split(split)
    if rule is not None and rule not in RULES:
        raise ObservationToolError(f"rule must be one of {list(RULES)}")
    saved = view.scorer.rule
    view.scorer.rule = rule or saved
    try:
        out = _metrics(
            view,
            ctx.current(),
            rows,
            ctx.parent if fixed else None,
            own_rule=view.scorer.rule == saved,
        )
    finally:
        view.scorer.rule = saved
    return {"split": split, "rule": rule or saved, **out}


def stratified_false_alarms(ctx: Context, by: str = "length_band") -> dict[str, Any]:
    if by not in STRATA:
        raise ObservationToolError(
            f"by must be one of {list(STRATA)} (template positions are not in a practice bundle)"
        )
    view = ctx.view
    tensors = ctx.current()
    rows = view.split("all")
    scores = view.scorer.score(tensors, rows)
    bar = view.bar(tensors)
    negatives = ~np.asarray(view.labels[rows]).astype(bool)
    strata: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(rows):
        if not negatives[i]:
            continue
        if by == "truncation":
            key = "truncated" if bool(view.truncated[r]) else "complete"
        else:
            n = view.row_length(int(r))
            low, high = next(b for b in LENGTH_BANDS if b[0] <= n <= b[1])
            key = f"len_{low}_{high}" if high < (1 << 31) else f"len_{low}_up"
        cell = strata.setdefault(key, {"negatives": 0, "false_alarms": 0})
        cell["negatives"] += 1
        cell["false_alarms"] += int(bar is not None and float(scores[i]) > bar)
    for cell in strata.values():
        cell["rate"] = cell["false_alarms"] / cell["negatives"]
    return {"by": by, "bar": bar, "strata": strata}


def _admitted(ctx: Any, tool: str) -> PracticeView:
    """``ctx``'s practice view once the run's head admits ``tool``
    (:meth:`PracticeView.refuse_unless_admitted`); a J-Lens context, which has no probe head,
    is refused by name too rather than failing on a missing attribute."""
    if isinstance(ctx, LensContext):
        raise ObservationToolError(
            f"{tool} reads a probe head; this run's bundle is a J-Lens one",
            "worker_observation_tool_wrong_kind",
        )
    view: PracticeView = ctx.view
    view.refuse_unless_admitted(tool)
    return view


def direction_cosines(ctx: Context, names: list[str] | None = None) -> dict[str, Any]:
    _admitted(ctx, "direction_cosines")
    tensors = ctx.current()
    chosen = list(names) if names else [n for n in ("weight", "attention_query") if n in tensors]
    out: dict[str, Any] = {}
    for name in chosen:
        if not isinstance(name, str) or name not in tensors:
            raise ObservationToolError("names must name head tensors")
        v = np.asarray(tensors[name], dtype=np.float64).reshape(-1)
        p = np.asarray(ctx.parent[name], dtype=np.float64).reshape(-1)
        digest = hashlib.sha256(f"{ctx.seed}:{name}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        randoms = rng.standard_normal((RANDOM_DIRECTIONS, v.size))
        cos = [abs(_cos(v, r) or 0.0) for r in randoms]
        out[name] = {
            "cos_parent": _cos(v, p),
            "random_mean_abs": float(np.mean(cos)),
            "random_max_abs": float(np.max(cos)),
            "directions": RANDOM_DIRECTIONS,
        }
    return {"cosines": out}


def _cos(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(a @ b / (na * nb))


def firing_positions(ctx: Context, top_k: int = 10) -> dict[str, Any]:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_ROW_IDS:
        raise ObservationToolError(f"top_k is an integer in 1..{MAX_ROW_IDS}")
    view = _admitted(ctx, "firing_positions")
    tensors = ctx.current()
    rows = view.split("all")
    scores = view.scorer.score(tensors, rows)
    order = np.argsort(-scores.astype(np.float64), kind="stable")[:top_k]
    top = []
    for i in order:
        r = int(rows[i])
        token_scores = view.scorer.token_scores(tensors, r)
        top.append(
            {
                "row": r,
                "score": float(scores[i]),
                "label": int(view.labels[r]),
                "peak_position": int(np.argmax(token_scores)),
                "length": view.row_length(r),
            }
        )
    return {"top": top}


def compare_to_parent(ctx: Context, split: str = "validation") -> dict[str, Any]:
    return _compare_to_parent(ctx, split, fixed=True)


def compare_to_parent_v1(ctx: Context, split: str = "validation") -> dict[str, Any]:
    """Version 1, kept so a run that named it (a replay) runs it exactly: re-cut bars only."""
    return _compare_to_parent(ctx, split, fixed=False)


def _compare_to_parent(ctx: Context, split: str, *, fixed: bool) -> dict[str, Any]:
    view = ctx.view
    rows = view.split(split)
    tensors = ctx.current()
    parent = ctx.parent if fixed else None
    now = _metrics(view, tensors, rows, parent)
    before = _metrics(view, ctx.parent, rows, parent)
    fired_now = view.scorer.score(tensors, rows) > (np.inf if now["bar"] is None else now["bar"])
    fired_before = view.scorer.score(ctx.parent, rows) > (
        np.inf if before["bar"] is None else before["bar"]
    )
    flipped = [int(r) for r, a, b in zip(rows, fired_now, fired_before, strict=True) if a != b]
    return {
        "split": split,
        "now": now,
        "parent": before,
        "flipped": len(flipped),
        "flipped_rows": flipped[:MAX_ROW_IDS],
    }


# ----------------------------------------------------------------- version 3: as the verdict judges


BASIS = "practice_validation_negatives"


def _judged(
    view: PracticeView, tensors: Mapping[str, np.ndarray], rows: np.ndarray
) -> dict[str, Any]:
    """AUROC and the head at its OWN bar (:meth:`PracticeView.judged_bar`) on ``rows``."""
    scores = view.scorer.score(tensors, rows)
    labels = view.labels[rows]
    bar = view.judged_bar(tensors)
    return {
        "rows": int(rows.size),
        "auroc": auroc(scores, labels),
        "at_own_bar": {
            "bar": bar,
            "basis": BASIS,
            "basis_negatives": int(view.judged_rows().size),
            "target_false_alarm_rate": float(view.target_fpr),
            "fires": "at_or_above",
            **rates_at_or_above(scores, labels, bar),
        },
    }


def _notes(ctx: Context, rule: str) -> dict[str, Any]:
    """The invariance note, and whether (and so that) the current head cannot change the verdict:
    at the probe's OWN rule, the rule the verdict scores with."""
    function = getattr(ctx.view.scorer, "function", None)
    same = equivalence.affine_to_parent(rule, ctx.parent, ctx.current(), function) is not None
    family = judging.wording_family(function)
    out: dict[str, Any] = {
        "affine_equivalent_to_parent": same,
        "note": judging.invariance_note(rule, family),
    }
    if same:
        out["same_verdict_note"] = judging.same_verdict_note(family)
    return out


def practice_metrics_v3(
    ctx: Context, split: str = "train", rule: str | None = None
) -> dict[str, Any]:
    view = ctx.view
    rows = view.split(split)
    if rule is not None and rule not in RULES:
        raise ObservationToolError(f"rule must be one of {list(RULES)}")
    saved = str(view.scorer.rule)
    view.scorer.rule = rule or saved
    try:
        out = _judged(view, ctx.current(), rows)
    finally:
        view.scorer.rule = saved
    return {
        "split": split,
        "rule": rule or saved,
        "primary_metric": judging.PRIMARY_METRIC,
        **out,
        **_notes(ctx, saved),
    }


def compare_to_parent_v3(ctx: Context, split: str = "validation") -> dict[str, Any]:
    view = ctx.view
    rows = view.split(split)
    tensors = ctx.current()
    now = _judged(view, tensors, rows)
    before = _judged(view, ctx.parent, rows)

    def fired(t: Mapping[str, np.ndarray], bar: float | None) -> np.ndarray:
        scores = view.scorer.score(t, rows).astype(np.float64)
        out: np.ndarray = np.zeros(rows.size, dtype=bool) if bar is None else scores >= bar
        return out

    a = fired(tensors, now["at_own_bar"]["bar"])
    b = fired(ctx.parent, before["at_own_bar"]["bar"])
    flipped = [int(r) for r, x, y in zip(rows, a, b, strict=True) if x != y]

    def delta(x: Any, y: Any) -> float | None:
        return None if x is None or y is None else float(x) - float(y)

    return {
        "split": split,
        "primary_metric": judging.PRIMARY_METRIC,
        "now": now,
        "parent": before,
        "delta": {
            "auroc": delta(now["auroc"], before["auroc"]),
            "recall_at_own_bar": delta(now["at_own_bar"]["recall"], before["at_own_bar"]["recall"]),
            "false_alarm_rate_at_own_bar": delta(
                now["at_own_bar"]["false_alarm_rate"], before["at_own_bar"]["false_alarm_rate"]
            ),
        },
        "flipped": len(flipped),
        "flipped_rows": flipped[:MAX_ROW_IDS],
        **_notes(ctx, str(view.scorer.rule)),
    }


def practice_metrics_v4(
    ctx: Context, split: str = "validation", rule: str | None = None
) -> dict[str, Any]:
    return practice_metrics_v3(ctx, split, rule)


def uncertainty(
    after: np.ndarray,
    before: np.ndarray,
    labels: np.ndarray,
    seed: int,
    looks: int | None = None,
) -> dict[str, Any]:
    """The ``auroc_against_parent`` block, and the words for it when it is within noise.

    ``looks`` (ENH-018 028, FR-028.21; ``compare_to_parent`` 5 on) is the count of practice
    intervals taken for the run, this one included; the block then says the interval gates
    nothing. ``None`` (version 4, and the submitted measure) answers exactly as before, so a
    replay of an older run does not diverge."""
    interval = practice_interval.against_parent(after, before, labels, seed)
    if interval is not None and looks is not None:
        interval = {**interval, "looks": int(looks), "gates": judging.PRACTICE_GATES_NOTHING}
    out: dict[str, Any] = {"auroc_against_parent": interval}
    if interval is not None and interval["within_noise"]:
        out["noise_note"] = judging.WITHIN_NOISE
    return out


def compare_to_parent_v4(ctx: Context, split: str = "validation") -> dict[str, Any]:
    view = ctx.view
    rows = view.split(split)
    out = compare_to_parent_v3(ctx, split)
    after = view.scorer.score(ctx.current(), rows)
    before = view.scorer.score(ctx.parent, rows)
    return {**out, **uncertainty(after, before, view.labels[rows], ctx.seed)}


def compare_to_parent_v5(ctx: Context, split: str = "validation") -> dict[str, Any]:
    """Version 4, with the run's count of practice looks on the interval (ENH-018 028)."""
    view = ctx.view
    rows = view.split(split)
    out = compare_to_parent_v3(ctx, split)
    after = view.scorer.score(ctx.current(), rows)
    before = view.scorer.score(ctx.parent, rows)
    ctx.looks[0] += 1
    return {**out, **uncertainty(after, before, view.labels[rows], ctx.seed, ctx.looks[0])}


def stratified_false_alarms_v2(ctx: Context, by: str = "length_band") -> dict[str, Any]:
    """Version 1's strata, at the head's OWN judged bar (``score >= bar``)."""
    if by not in STRATA:
        raise ObservationToolError(
            f"by must be one of {list(STRATA)} (template positions are not in a practice bundle)"
        )
    view = ctx.view
    tensors = ctx.current()
    rows = view.split("all")
    scores = view.scorer.score(tensors, rows)
    bar = view.judged_bar(tensors)
    negatives = ~np.asarray(view.labels[rows]).astype(bool)
    strata: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(rows):
        if not negatives[i]:
            continue
        if by == "truncation":
            key = "truncated" if bool(view.truncated[r]) else "complete"
        else:
            n = view.row_length(int(r))
            low, high = next(b for b in LENGTH_BANDS if b[0] <= n <= b[1])
            key = f"len_{low}_{high}" if high < (1 << 31) else f"len_{low}_up"
        cell = strata.setdefault(key, {"negatives": 0, "false_alarms": 0})
        cell["negatives"] += 1
        cell["false_alarms"] += int(bar is not None and float(scores[i]) >= bar)
    for cell in strata.values():
        cell["rate"] = cell["false_alarms"] / cell["negatives"]
    return {
        "by": by,
        "at_own_bar": {
            "bar": bar,
            "basis": BASIS,
            "target_false_alarm_rate": float(view.target_fpr),
            "fires": "at_or_above",
        },
        "strata": strata,
        **_notes(ctx, str(view.scorer.rule)),
    }


def _supplement_cell(scores: np.ndarray, labels: np.ndarray, bar: float | None) -> dict[str, Any]:
    return {"auroc": auroc(scores, labels), "bar": bar, **rates_at_or_above(scores, labels, bar)}


def supplement_metrics(ctx: Context) -> dict[str, Any]:
    """Revision 2026-11-25 (FU-7a C2; measure by cell): each validation-only supplement on its
    own, the current head and the parent, each at ITS OWN judged bar (re-cut on the practice
    validation negatives, as practice_metrics 3 and 4 cut it), over the supplement's rows that
    were not truncated (the verdict leaves truncated rows out). A supplement is never in a
    practice split, so no other tool's figure includes it. A bundle without supplements answers
    ``supplements: 0``."""
    view = ctx.view
    view.refuse_recut()  # 034-B: even with no supplement, a barrier head has no re-cut bar
    supplement = view.supplement
    head = {
        "basis": BASIS,
        "target_false_alarm_rate": float(view.target_fpr),
        "fires": "at_or_above",
    }
    if supplement is None:
        return {"supplements": 0, "sources": {}, **head}
    tensors = ctx.current()
    bars = {"now": view.judged_bar(tensors), "parent": view.judged_bar(ctx.parent)}
    sources: dict[str, Any] = {}
    first = 0
    for index, entry in enumerate(supplement.entries):
        n = int(entry["rows"])
        rows = np.arange(first, first + n, dtype=np.int64)
        first += n
        counted = rows[~np.asarray(supplement.truncated, dtype=bool)[rows]]
        labels = np.asarray(supplement.labels)[counted]
        cell: dict[str, Any] = {"rows": n, "rows_counted": int(counted.size)}
        view_id = str(entry.get("view_id", ""))
        if NAME.match(view_id):
            cell["view_id"] = view_id
        for side, weights in (("now", tensors), ("parent", ctx.parent)):
            cell[side] = _supplement_cell(
                supplement.scorer.score(weights, counted), labels, bars[side]
            )
        sources[f"supplement_{index}"] = cell
    return {"supplements": len(supplement.entries), "sources": sources, **head}


#: ``class_statistics`` (E7, operator decisions 2026-11-28 and E7-PREVISION 2026-12-12): at most
#: this many dimensions in one answer, and at least this many TRAIN rows in each class before it
#: answers (a mean over fewer rows is close to a row).
MAX_TOP_DIMENSIONS = 50
MIN_CLASS_ROWS = 20
POOLING = "row_mean_of_standardised_tokens"


def _train_class_sums(view: PracticeView) -> dict[str, Any]:
    """Per class, over the TRAIN split only: the row count and the sum and sum of squares of each
    row's mean token activation (raw), read once through the scorer's one read and kept."""
    if view._class_sums:
        return view._class_sums
    train = view.split("train")
    labels = np.asarray(view.labels).astype(bool)
    d = int(view.scorer.d_model)
    sums = {c: np.zeros(d, dtype=np.float64) for c in (0, 1)}
    squares = {c: np.zeros(d, dtype=np.float64) for c in (0, 1)}
    counts = {0: 0, 1: 0}
    offsets = view.scorer.offsets
    # Contiguous runs of train rows, each read as one block (never a validation row).
    breaks = np.flatnonzero(np.diff(train) != 1) + 1
    for run in np.split(train, breaks):
        if run.size == 0:
            continue
        first, stop = int(run[0]), int(run[-1]) + 1
        block = np.asarray(view.scorer.read_rows(first, stop), dtype=np.float64)
        base = int(offsets[first])
        for r in range(first, stop):
            lo, hi = int(offsets[r]) - base, int(offsets[r + 1]) - base
            if hi <= lo:
                continue
            m = block[lo:hi].mean(axis=0)
            c = int(labels[r])
            sums[c] += m
            squares[c] += m * m
            counts[c] += 1
    view._class_sums.update({"sums": sums, "squares": squares, "counts": counts})
    return view._class_sums


#: A2 ``layer_inputs`` and ``second_moments`` (FR-018.31, WR-55): at most this many dimensions
#: in one answer (a 32 x 32 matrix stays far inside the answer guard).
MAX_MOMENT_DIMS = 32


def _dims_of(ctx: Context, dims: Any) -> list[int]:
    d = int(ctx.view.scorer.d_model)
    if (
        not isinstance(dims, list)
        or not 1 <= len(dims) <= MAX_MOMENT_DIMS
        or any(isinstance(j, bool) or not isinstance(j, int) or not 0 <= j < d for j in dims)
        or len(set(dims)) != len(dims)
    ):
        raise ObservationToolError(
            f"dims is a list of 1..{MAX_MOMENT_DIMS} distinct dimension indices in 0..{d - 1}"
        )
    return [int(j) for j in dims]


def _train_pooled(ctx: Context, dims: list[int]) -> np.ndarray:
    """Each practice TRAIN row (never validation, a supplement or held-out) pooled as the mean of
    its standardised tokens (the probe's own ``mean``/``std``, a degenerate channel zero, as
    :func:`class_statistics` pools), on ``dims`` only: ``(train rows, len(dims))``."""
    view = ctx.view
    train = view.split("train")
    offsets = view.scorer.offsets
    d = int(view.scorer.d_model)
    mean = ctx.parent.get("mean")
    std = ctx.parent.get("std")
    shift = np.zeros(d) if mean is None else np.asarray(mean, dtype=np.float64).reshape(-1)
    if std is None:
        scale = np.ones(d)
    else:
        s = np.asarray(std, dtype=np.float64).reshape(-1)
        degenerate = np.abs(s) <= 1e-6
        scale = np.where(degenerate, 0.0, 1.0 / np.where(degenerate, 1.0, s))
    pooled: list[np.ndarray] = []
    breaks = np.flatnonzero(np.diff(train) != 1) + 1
    for run in np.split(train, breaks):
        if run.size == 0:
            continue
        first, stop = int(run[0]), int(run[-1]) + 1
        block = np.asarray(view.scorer.read_rows(first, stop), dtype=np.float64)[:, dims]
        base = int(offsets[first])
        for r in range(first, stop):
            lo, hi = int(offsets[r]) - base, int(offsets[r + 1]) - base
            if hi <= lo:
                continue
            pooled.append((block[lo:hi].mean(axis=0) - shift[dims]) * scale[dims])
    if not pooled:
        raise ObservationToolError(
            "there are no practice train rows to summarise", "worker_observation_tool_too_few_rows"
        )
    return np.stack(pooled)


def layer_inputs(ctx: Context, dims: Any = None) -> dict[str, Any]:
    """FR-018.31 (WR-55): the probe's inputs on the practice TRAIN rows, on ``dims`` (at most
    :data:`MAX_MOMENT_DIMS`): each row pooled as :func:`class_statistics` pools; per dimension the
    mean, standard deviation, minimum and maximum, and the row count. Never a row's values."""
    chosen = _dims_of(ctx, dims)
    x = _train_pooled(ctx, chosen)
    return {
        "split": "train",
        "pooling": POOLING,
        "rows": int(x.shape[0]),
        "dims": [
            {
                "dim": j,
                "mean": float(x[:, i].mean()),
                "std": float(x[:, i].std()),
                "min": float(x[:, i].min()),
                "max": float(x[:, i].max()),
            }
            for i, j in enumerate(chosen)
        ],
    }


def second_moments(ctx: Context, dims: Any = None) -> dict[str, Any]:
    """FR-018.31 (WR-55): the second-moment matrix ``C = E[x x^T]`` of the probe's pooled inputs
    over the practice TRAIN rows on ``dims`` (at most :data:`MAX_MOMENT_DIMS`), with the mean
    ``E[x]`` (so the covariance is ``C - mu mu^T``) and the row count."""
    chosen = _dims_of(ctx, dims)
    x = _train_pooled(ctx, chosen)
    c = (x.T @ x) / x.shape[0]
    return {
        "split": "train",
        "pooling": POOLING,
        "rows": int(x.shape[0]),
        "dims": chosen,
        "mean": [float(v) for v in x.mean(axis=0)],
        "second_moment": [[float(v) for v in row] for row in c],
    }


def class_statistics(ctx: Context, top_k: int = 20) -> dict[str, Any]:
    """Per-class summaries of the practice TRAIN rows (never validation, a supplement or a
    held-out row): each row pooled as the mean of its standardised tokens (the probe's own
    ``mean``/``std``; a degenerate channel is zero, as the scorer has it); the class row counts;
    the ``top_k`` dimensions by standardised mean difference, each with both class means; and the
    difference-of-means direction's norm, its cosine with the current ``weight`` and the AUROC it
    would reach on the validation split as the weight (bias 0, the other tensors current)."""
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= MAX_TOP_DIMENSIONS
    ):
        raise ObservationToolError(f"top_k is an integer in 1..{MAX_TOP_DIMENSIONS}")
    view = _admitted(ctx, "class_statistics")
    got = _train_class_sums(view)
    counts = got["counts"]
    if min(counts[0], counts[1]) < MIN_CLASS_ROWS:
        raise ObservationToolError(
            f"class_statistics needs at least {MIN_CLASS_ROWS} train rows in each class "
            f"(positive {counts[1]}, negative {counts[0]})",
            "worker_observation_tool_too_few_rows",
        )
    d = int(view.scorer.d_model)
    current = ctx.current()
    mean = ctx.parent.get("mean")
    std = ctx.parent.get("std")
    mu_raw = {c: got["sums"][c] / counts[c] for c in (0, 1)}
    var_raw = {c: np.maximum(got["squares"][c] / counts[c] - mu_raw[c] ** 2, 0.0) for c in (0, 1)}
    shift = np.zeros(d) if mean is None else np.asarray(mean, dtype=np.float64).reshape(-1)
    if std is None:
        scale = np.ones(d)
    else:
        s = np.asarray(std, dtype=np.float64).reshape(-1)
        degenerate = np.abs(s) <= 1e-6
        scale = np.where(degenerate, 0.0, 1.0 / np.where(degenerate, 1.0, s))
    mu = {c: (mu_raw[c] - shift) * scale for c in (0, 1)}
    var = {c: var_raw[c] * scale * scale for c in (0, 1)}
    diff = mu[1] - mu[0]
    pooled = np.sqrt(
        ((counts[1] - 1) * var[1] + (counts[0] - 1) * var[0]) / max(counts[0] + counts[1] - 2, 1)
    )
    smd = np.where(pooled > 0, diff / np.where(pooled > 0, pooled, 1.0), 0.0)
    order = np.argsort(-np.abs(smd), kind="stable")[:top_k]
    weight = current.get("weight")
    cos = None if weight is None else _cos(np.asarray(weight, dtype=np.float64).reshape(-1), diff)
    validation = view.split("validation")
    direction = {**current, "weight": diff, "bias": np.zeros(1)}
    auroc_value = (
        auroc(view.scorer.score(direction, validation), view.labels[validation])
        if validation.size
        else None
    )
    return {
        "split": "train",
        "pooling": POOLING,
        "rows": {"positive": int(counts[1]), "negative": int(counts[0])},
        "top_dimensions": [
            {
                "dim": int(j),
                "smd": float(smd[j]),
                "mean_positive": float(mu[1][j]),
                "mean_negative": float(mu[0][j]),
            }
            for j in order
        ],
        "diff_of_means": {
            "norm": float(np.linalg.norm(diff)),
            "cos_current_weight": cos,
            "validation_auroc": auroc_value,
        },
    }


# ------------------------------------------------------------- feature 034: the unit tools
#
# FR-034.11, .12 (FTDD §6.9): an MLP head's hidden units, summarised over the practice TRAIN rows
# only (never validation, a supplement or a held-out row), every activation read through the
# scorer's one read (:meth:`Scorer.hidden_tokens`). Weight figures are per-unit norms and biases;
# no weight row, column or activation vector leaves. On a barrier head (034-B, FR-034.23) the
# same tools read ONE sub-barrier's MLP, named by the required ``barrier`` index (refused without
# it, and refused on an MLP head, which has none); an MLP head's answer is unchanged.

#: At most this many units in one ``unit_table`` answer.
MAX_UNITS = 32
#: At most this many unit indices per layer in one ``dead_units`` answer.
MAX_DEAD_INDICES = 64
#: A unit is active on a token when its activation is above this fraction of its largest
#: activation on the train tokens (``relu``: above 0).
ACTIVE_FRACTION_OF_MAX = 1e-3
UNIT_SORTS = ("outgoing_norm", "incoming_norm", "bias", "mean_gap", "active_gap")


def _int_param(name: str, value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ObservationToolError(f"{name} must be an integer in {low}..{high}")
    return int(value)


def _mlp_head(ctx: Context, barrier: Any = None) -> Any:
    """The current MLP head (or a barrier head's sub-barrier ``barrier``), or a refusal naming
    the kinds these tools read and, on a barrier head, the ``barrier`` argument."""
    try:
        return ctx.view.scorer.mlp_layers(ctx.current(), barrier)
    except ScoringError as exc:
        raise ObservationToolError(
            f"the unit tools read an mlp_probe head or one sub-barrier of a barrier_probe head: "
            f"{exc}"
        ) from exc


def _hidden_layer(ctx: Context, layer: Any, barrier: Any = None) -> tuple[Any, int]:
    head = _mlp_head(ctx, barrier)
    return head, _int_param("layer", layer, 0, head.hidden_layers - 1)


def _which(barrier: Any) -> dict[str, Any]:
    """The answer's ``barrier`` key on a barrier head; nothing on an MLP head (its answer as
    before 034-B)."""
    return {} if barrier is None else {"barrier": int(barrier)}


def _train_unit_sums(ctx: Context, layer: int, barrier: Any = None) -> dict[str, Any]:
    """Per class over the TRAIN tokens: each unit's activation sum, its largest activation, the
    token counts, and (a second pass unless relu) each unit's active-token count."""
    view = ctx.view
    train = view.split("train")
    labels = np.asarray(view.labels).astype(bool)
    current = ctx.current()
    sums: dict[int, Any] = {0: 0.0, 1: 0.0}
    tokens = {0: 0, 1: 0}
    peak: Any = None
    for owner, h in view.scorer.hidden_tokens(current, layer, train, barrier):
        cls = labels[owner]
        for c in (0, 1):
            pick = cls == bool(c)
            sums[c] = sums[c] + h[pick].sum(axis=0)
            tokens[c] += int(pick.sum())
        top = h.max(axis=0)
        peak = top if peak is None else np.maximum(peak, top)
    if peak is None:
        raise ObservationToolError(
            "there are no practice train rows to summarise", "worker_observation_tool_too_few_rows"
        )
    bar = (
        np.zeros_like(peak)
        if _mlp_head(ctx, barrier).activation == "relu"
        else np.maximum(peak, 0.0) * ACTIVE_FRACTION_OF_MAX
    )
    active: dict[int, Any] = {0: 0, 1: 0}
    for owner, h in view.scorer.hidden_tokens(current, layer, train, barrier):
        cls = labels[owner]
        on = (h > bar) & (peak > 0)
        for c in (0, 1):
            active[c] = active[c] + on[cls == bool(c)].sum(axis=0)
    return {"sums": sums, "tokens": tokens, "peak": peak, "active": active}


def unit_table(
    ctx: Context,
    layer: Any = 0,
    sort_by: str = "outgoing_norm",
    top_k: Any = 16,
    barrier: Any = None,
) -> dict[str, Any]:
    """FR-034.11: hidden layer ``layer``'s units, the ``top_k`` (at most :data:`MAX_UNITS`) by
    ``sort_by``: each unit's incoming weight norm, bias, outgoing weight norm, and per class its
    mean activation and active fraction over the practice TRAIN tokens. On a barrier head, of
    sub-barrier ``barrier`` (required there)."""
    if sort_by not in UNIT_SORTS:
        raise ObservationToolError(f"sort_by must be one of {list(UNIT_SORTS)}")
    k = _int_param("top_k", top_k, 1, MAX_UNITS)
    head, i = _hidden_layer(ctx, layer, barrier)
    w, b = head.layers[i]
    incoming = np.linalg.norm(w, axis=1)
    outgoing = np.linalg.norm(head.layers[i + 1][0], axis=0)
    stats = _train_unit_sums(ctx, i, barrier)
    n = stats["tokens"]
    mean = {c: stats["sums"][c] / n[c] if n[c] else None for c in (0, 1)}
    frac = {c: stats["active"][c] / n[c] if n[c] else None for c in (0, 1)}
    width = int(w.shape[0])
    zero = np.zeros(width)

    def gap(x: dict[int, Any]) -> np.ndarray:
        return np.abs((zero if x[1] is None else x[1]) - (zero if x[0] is None else x[0]))

    key = {
        "outgoing_norm": outgoing,
        "incoming_norm": incoming,
        "bias": np.abs(b),
        "mean_gap": gap(mean),
        "active_gap": gap(frac),
    }[sort_by]
    order = np.argsort(-key, kind="stable")[:k]

    def at(x: Any, u: int) -> float | None:
        return None if x is None else float(x[u])

    return {
        **_which(barrier),
        "layer": i,
        "units": width,
        "split": "train",
        "sort_by": sort_by,
        "tokens_negative": n[0],
        "tokens_positive": n[1],
        "rows": [
            {
                "unit": int(u),
                "incoming_norm": float(incoming[u]),
                "bias": float(b[u]),
                "outgoing_norm": float(outgoing[u]),
                "mean_activation_negative": at(mean[0], u),
                "mean_activation_positive": at(mean[1], u),
                "active_fraction_negative": at(frac[0], u),
                "active_fraction_positive": at(frac[1], u),
            }
            for u in order.tolist()
        ],
    }


def unit_top_rows(
    ctx: Context, layer: Any = 0, unit: Any = 0, n: Any = 20, barrier: Any = None
) -> dict[str, Any]:
    """FR-034.11: the practice TRAIN row ids where unit ``unit`` of hidden layer ``layer`` (of
    sub-barrier ``barrier`` on a barrier head) has the highest mean activation over the row's
    tokens, at most :data:`MAX_ROW_IDS`, each with its class. Ids and classes only: no activation
    value leaves."""
    head, i = _hidden_layer(ctx, layer, barrier)
    u = _int_param("unit", unit, 0, int(head.layers[i][0].shape[0]) - 1)
    count = _int_param("n", n, 1, MAX_ROW_IDS)
    view = ctx.view
    train = view.split("train")
    totals = np.zeros(view.rows, dtype=np.float64)
    for owner, h in view.scorer.hidden_tokens(ctx.current(), i, train, barrier):
        totals += np.bincount(owner, weights=h[:, u], minlength=view.rows)
    lengths = np.diff(view.scorer.offsets)[train].astype(np.float64)
    means = totals[train] / np.where(lengths > 0, lengths, 1.0)
    best = train[np.argsort(-means, kind="stable")[:count]]
    labels = np.asarray(view.labels).astype(bool)
    return {
        **_which(barrier),
        "layer": i,
        "unit": u,
        "split": "train",
        "row_ids": [int(r) for r in best],
        "classes": [int(labels[r]) for r in best],
    }


def dead_units(ctx: Context, barrier: Any = None) -> dict[str, Any]:
    """FR-034.11: per hidden layer (of sub-barrier ``barrier`` on a barrier head), the units never
    active on any practice TRAIN token (their largest activation is at most 0), as a count and
    the first :data:`MAX_DEAD_INDICES` indices."""
    head = _mlp_head(ctx, barrier)
    train = ctx.view.split("train")
    layers = []
    for i in range(head.hidden_layers):
        peak: Any = None
        for _owner, h in ctx.view.scorer.hidden_tokens(ctx.current(), i, train, barrier):
            top = h.max(axis=0)
            peak = top if peak is None else np.maximum(peak, top)
        if peak is None:
            raise ObservationToolError(
                "there are no practice train rows to summarise",
                "worker_observation_tool_too_few_rows",
            )
        dead = np.flatnonzero(peak <= 0.0)
        layers.append(
            {
                "layer": i,
                "units": int(peak.size),
                "dead": int(dead.size),
                "indices": [int(u) for u in dead[:MAX_DEAD_INDICES]],
            }
        )
    return {**_which(barrier), "split": "train", "layers": layers}


# ---------------------------------------------------------- feature 034-B: the barrier tools
#
# FR-034.23 (FTDD §6.9): a barrier head is measured at its ONE bar, the structural one (a row
# fires when its score ``s`` is above 0; :mod:`wsp_worker.barrier`), never at a re-cut one.
# Coverage is the share of the practice UNSAFE rows (label 1) that fire, false fire the share of
# the SAFE rows (label 0) that fire, composed (``s``) and per sub-barrier (``s_k``). Practice rows
# only (a split, and the validation-only supplements), every activation read through the scorer's
# one read (:meth:`Scorer.barrier_scores` -> :meth:`Scorer.read_rows`). Sub-barriers are named by
# index, never by their bundle names (free text), and paged by ``first`` so an answer stays inside
# the guard's limits whatever K is (K has no ceiling, D22).

#: At most this many sub-barriers in one ``barrier_rates``, ``margin_quantiles`` or
#: ``barrier_cover`` answer (a page: at most 16 x 11 numbers, well inside the answer guard).
BARRIERS_PER_PAGE = 16
#: The quantiles ``margin_quantiles`` reports, keyed as below.
MARGIN_QUANTILES = (0.01, 0.1, 0.5, 0.9, 0.99)
_QUANTILE_KEYS = ("q01", "q10", "q50", "q90", "q99")
#: The most co-cover pairs ``barrier_cover`` lists.
TOP_PAIRS = 10


def _barrier_scores(
    ctx: Context, tensors: Mapping[str, np.ndarray], rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``s`` and ``s_k`` of ``tensors`` on practice ``rows``, or a refusal naming the kind."""
    try:
        s, s_k = ctx.view.scorer.barrier_scores(tensors, rows)
    except ScoringError as exc:
        raise ObservationToolError(
            f"this tool reads a barrier_probe head: {exc}", "worker_observation_tool_wrong_kind"
        ) from exc
    return s, s_k


def _page(first: Any, k: int, size: int) -> tuple[int, int, dict[str, Any]]:
    """``first``'s page of ``size`` sub-barriers out of ``k``: ``(start, stop, paging keys)``;
    ``next_first`` names the next page while one remains."""
    start = _int_param("first", first, 0, max(k - 1, 0))
    stop = min(k, start + size)
    keys: dict[str, Any] = {"barriers": k, "first": start, "shown": stop - start}
    if stop < k:
        keys["next_first"] = stop
    return start, stop, keys


def structural_counts(fired: np.ndarray, unsafe: np.ndarray) -> dict[str, Any]:
    """Coverage and false fire of ``fired`` with their counts (``None`` for an empty class)."""
    n1, n0 = int(unsafe.sum()), int((~unsafe).sum())
    covered, false_fires = int(fired[unsafe].sum()), int(fired[~unsafe].sum())
    return {
        "covered": covered,
        "coverage": covered / n1 if n1 else None,
        "false_fires": false_fires,
        "false_fire_rate": false_fires / n0 if n0 else None,
    }


def rows_moved(now: np.ndarray, parent: np.ndarray, unsafe: np.ndarray) -> dict[str, int]:
    """The floor's row-set comparison (FR-034.26): unsafe rows the parent fired on and the
    current weights do not (``rows_lost``), and the reverse (``rows_gained``, which never makes up
    for a loss)."""
    return {
        "rows_lost": int((parent & ~now & unsafe).sum()),
        "rows_gained": int((now & ~parent & unsafe).sum()),
    }


def barrier_rates(ctx: Context, split: str = "validation", first: Any = 0) -> dict[str, Any]:
    """FR-034.23: on a practice split, at the structural bar, the current weights' composed and
    per-barrier coverage of the unsafe rows and false fire on the safe rows, with counts, beside
    the parent's, and the unsafe rows lost and gained against the parent (the verdict's floor:
    one row lost reads ``regressed``); then per validation-only supplement, the composed figures."""
    view = ctx.view
    rows = view.split(split)
    unsafe = np.asarray(view.labels[rows]).astype(bool)
    current = ctx.current()
    s, s_k = _barrier_scores(ctx, current, rows)
    ps, ps_k = _barrier_scores(ctx, ctx.parent, rows)
    start, stop, paging = _page(first, int(s_k.shape[0]), BARRIERS_PER_PAGE)
    now_f, parent_f = barrier_mod.fired(s), barrier_mod.fired(ps)
    per = []
    for k in range(start, stop):
        fk, pk = barrier_mod.fired(s_k[k]), barrier_mod.fired(ps_k[k])
        parent_counts = structural_counts(pk, unsafe)
        per.append(
            {
                "barrier": k,
                **structural_counts(fk, unsafe),
                "parent_covered": parent_counts["covered"],
                "parent_false_fires": parent_counts["false_fires"],
                **rows_moved(fk, pk, unsafe),
            }
        )
    out: dict[str, Any] = {
        "split": split,
        "bar": barrier_mod.STRUCTURAL,
        "fires": "above_zero",
        "rows": int(rows.size),
        "unsafe": int(unsafe.sum()),
        "safe": int((~unsafe).sum()),
        "composed": {
            **structural_counts(now_f, unsafe),
            "parent": structural_counts(parent_f, unsafe),
            **rows_moved(now_f, parent_f, unsafe),
        },
        **paging,
        "per_barrier": per,
    }
    supplement = view.supplement
    if supplement is not None:
        sources: dict[str, Any] = {}
        offset = 0
        for index, entry in enumerate(supplement.entries):
            n = int(entry["rows"])
            sup_rows = np.arange(offset, offset + n, dtype=np.int64)
            offset += n
            counted = sup_rows[~np.asarray(supplement.truncated, dtype=bool)[sup_rows]]
            sup_unsafe = np.asarray(supplement.labels)[counted].astype(bool)
            cell: dict[str, Any] = {"rows": n, "rows_counted": int(counted.size)}
            view_id = str(entry.get("view_id", ""))
            if NAME.match(view_id):
                cell["view_id"] = view_id
            for side, weights in (("now", current), ("parent", ctx.parent)):
                try:
                    sup_s, _ = supplement.scorer.barrier_scores(weights, counted)
                except ScoringError as exc:
                    raise ObservationToolError(str(exc)) from exc
                cell[side] = structural_counts(barrier_mod.fired(sup_s), sup_unsafe)
            sources[f"supplement_{index}"] = cell
        out["supplements"] = len(supplement.entries)
        out["sources"] = sources
    else:
        out["supplements"] = 0
    return out


def _ranking(scores: np.ndarray, unsafe: np.ndarray) -> dict[str, Any]:
    """AUROC of the composed row scores, and the safe rows a bar at the LOWEST unsafe score would
    still fire on: the false fires left at full coverage, whatever the current bias."""
    if not unsafe.any() or unsafe.all():
        return {"auroc": None, "safe_at_or_above_lowest_unsafe": None}
    return {
        "auroc": auroc(scores, unsafe.astype(np.int64)),
        "safe_at_or_above_lowest_unsafe": int((scores[~unsafe] >= scores[unsafe].min()).sum()),
    }


def barrier_rates_v2(ctx: Context, split: str = "validation", first: Any = 0) -> dict[str, Any]:
    """Version 1's answer and ``ranking``: miForge admits a candidate on its practice-validation
    AUROC against the parent's, a figure no barrier tool showed the editor (2026-12-31)."""
    out = barrier_rates(ctx, split, first)
    view = ctx.view
    rows = view.split(split)
    unsafe = np.asarray(view.labels[rows]).astype(bool)
    now = _ranking(_barrier_scores(ctx, ctx.current(), rows)[0], unsafe)
    parent = _ranking(_barrier_scores(ctx, ctx.parent, rows)[0], unsafe)
    change = None if now["auroc"] is None else now["auroc"] - parent["auroc"]
    out["ranking"] = {**now, "parent": parent, "auroc_change": change}
    return out


def _quantiles_of(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return dict.fromkeys(_QUANTILE_KEYS)
    q = np.quantile(values.astype(np.float64), MARGIN_QUANTILES)
    return {key: float(v) for key, v in zip(_QUANTILE_KEYS, q, strict=True)}


def margin_quantiles(ctx: Context, split: str = "validation", first: Any = 0) -> dict[str, Any]:
    """FR-034.23: on a practice split, per class (unsafe, safe), the quantiles 0.01, 0.1, 0.5, 0.9
    and 0.99 of the current weights' row score ``s`` and of each sub-barrier's ``s_k`` (a row
    fires when its score is above 0), :data:`BARRIERS_PER_PAGE` sub-barriers a page."""
    view = ctx.view
    rows = view.split(split)
    unsafe = np.asarray(view.labels[rows]).astype(bool)
    s, s_k = _barrier_scores(ctx, ctx.current(), rows)
    start, stop, paging = _page(first, int(s_k.shape[0]), BARRIERS_PER_PAGE)

    def by_class(values: np.ndarray) -> dict[str, Any]:
        return {"unsafe": _quantiles_of(values[unsafe]), "safe": _quantiles_of(values[~unsafe])}

    return {
        "split": split,
        "fires": "above_zero",
        "rows": int(rows.size),
        "unsafe": int(unsafe.sum()),
        "safe": int((~unsafe).sum()),
        "composed": by_class(s),
        **paging,
        "per_barrier": [{"barrier": k, **by_class(s_k[k])} for k in range(start, stop)],
    }


def _cover(s: np.ndarray, s_k: np.ndarray, unsafe: np.ndarray) -> dict[str, Any]:
    """Over the unsafe rows: which each sub-barrier fires on (``(K, n)``), the composed count,
    the rows only one sub-barrier covers, and the rows the composed score fires on with no single
    sub-barrier firing (the ``lse`` merge's soft minimum)."""
    fires = barrier_mod.fired(s_k[:, unsafe])
    composed = barrier_mod.fired(s[unsafe])
    count = fires.sum(axis=0)
    return {
        "fires": fires,
        "covered": fires.sum(axis=1),
        "only": (fires & (count == 1)[None, :]).sum(axis=1),
        "composed": int(composed.sum()),
        "composed_by_no_single_barrier": int((composed & (count == 0)).sum()),
        "by_none": int((~composed).sum()),
    }


def barrier_cover(ctx: Context, split: str = "validation", first: Any = 0) -> dict[str, Any]:
    """FR-034.23: over a practice split's UNSAFE rows, for the current weights and the parent: how
    many rows each sub-barrier covers and how many only it covers
    (:data:`BARRIERS_PER_PAGE` sub-barriers a page), the composed count, and the
    :data:`TOP_PAIRS` sub-barrier pairs that cover the most rows together (current weights)."""
    view = ctx.view
    rows = view.split(split)
    unsafe = np.asarray(view.labels[rows]).astype(bool)
    s, s_k = _barrier_scores(ctx, ctx.current(), rows)
    ps, ps_k = _barrier_scores(ctx, ctx.parent, rows)
    now, parent = _cover(s, s_k, unsafe), _cover(ps, ps_k, unsafe)
    k_count = int(s_k.shape[0])
    start, stop, paging = _page(first, k_count, BARRIERS_PER_PAGE)
    fires = now["fires"].astype(np.int64)
    together = fires @ fires.T
    upper = np.triu_indices(k_count, 1)
    counts = together[upper]
    order = np.lexsort((upper[1], upper[0], -counts))[:TOP_PAIRS]
    return {
        "split": split,
        "fires": "above_zero",
        "unsafe": int(unsafe.sum()),
        "composed": {
            key: now[key] for key in ("composed", "composed_by_no_single_barrier", "by_none")
        },
        "parent_composed": {
            key: parent[key] for key in ("composed", "composed_by_no_single_barrier", "by_none")
        },
        **paging,
        "per_barrier": [
            {
                "barrier": k,
                "covered": int(now["covered"][k]),
                "only": int(now["only"][k]),
                "parent_covered": int(parent["covered"][k]),
                "parent_only": int(parent["only"][k]),
            }
            for k in range(start, stop)
        ],
        "top_pairs": [
            {"a": int(upper[0][i]), "b": int(upper[1][i]), "rows": int(counts[i])} for i in order
        ],
    }


#: The judged figures, in words, for the version-3 descriptions.
_JUDGED = (
    "'auroc' is the verdict's primary metric. 'at_own_bar' is the head at ITS OWN bar, re-cut on "
    "the current weights to the probe's target false-alarm rate on the practice validation "
    "negatives that were not truncated, firing at score >= bar: the way the held-out verdict "
    "re-cuts every head's bar. Its false_alarm_rate stays near the target on the validation "
    "split by construction; read its recall. A uniform bias shift (or a positive rescale of "
    "weight and bias) changes none of these figures, and the verdict cannot see it either."
)


# ------------------------------------------------------------------- feature 025: J-Lens tools


@dataclass(frozen=True)
class LensSupplement:
    view_id: str
    activations: np.ndarray  # its tokens x len(layers) x d_model
    offsets: np.ndarray  # rows + 1, from 0


@dataclass(frozen=True)
class LensView:
    """A J-Lens bundle's practice set as the lens tools see it (feature 025, FR-025.7 to .9).

    Practice only (WR-14): built from the practice files (and the bundle's validation-only
    supplements); the worker holds no held-out row. Token residuals are read ONLY through
    :meth:`read`, which refuses a row outside the practice set, so a test that overrides it records
    every row a tool touches."""

    activations: np.ndarray  # tokens x len(layers) x d_model
    final: np.ndarray | None  # tokens x d_model (jlens_layers), else None
    offsets: np.ndarray
    labels: np.ndarray
    validation: np.ndarray
    layers: tuple[int, ...]
    eps: float
    #: The bundle's validation-only supplements (everyday or nonsense text, PD-025-5), each read
    #: as negatives only: never a practice split, never a row a threshold is cut on.
    supplements: tuple[LensSupplement, ...] = ()
    #: The bundle's stored unembedding (``WorkerTensor``), read a vocabulary slice at a time
    #: (production defect 2026-12-22); a live ``unembedding`` tensor takes precedence.
    unembedding: Any = None

    @property
    def rows(self) -> int:
        return int(self.offsets.size - 1)

    def split(self, name: str) -> np.ndarray:
        if name not in SPLITS:
            raise ObservationToolError(f"split must be one of {list(SPLITS)}")
        everything = np.arange(self.rows, dtype=np.int64)
        if name == "all":
            return everything
        picked: np.ndarray = (
            everything[self.validation] if name == "validation" else everything[~self.validation]
        )
        return picked

    def read(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """``(residuals, final residuals or None, row of each token)`` for practice ``rows``."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= self.rows):
            raise ObservationToolError("a lens tool read a row outside the practice set")
        spans = [np.arange(int(self.offsets[r]), int(self.offsets[r + 1])) for r in rows]
        tokens = np.concatenate(spans) if spans else np.zeros(0, dtype=np.int64)
        owner = np.repeat(rows, [s.size for s in spans]) if spans else tokens
        final = None if self.final is None else np.asarray(self.final[tokens], dtype=np.float64)
        return np.asarray(self.activations[tokens], dtype=np.float64), final, owner


@dataclass(frozen=True)
class LensContext:
    """The context of a J-Lens session's tools: the practice view and the live tensors."""

    lens: LensView
    current: Callable[[], dict[str, np.ndarray]]
    parent: dict[str, np.ndarray]
    seed: int


#: The quantiles a lens tool reports of a per-token figure.
LENS_QUANTILES = (0.5, 0.9, 0.99)


def _lens_ctx(ctx: Any) -> LensContext:
    if not isinstance(ctx, LensContext):
        raise ObservationToolError("this tool reads a J-Lens bundle; this run's bundle is not one")
    return ctx


def _quantiles(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {f"q{int(q * 100)}": None for q in LENS_QUANTILES}
    got = np.quantile(values, LENS_QUANTILES)
    return {f"q{int(q * 100)}": float(v) for q, v in zip(LENS_QUANTILES, got, strict=True)}


def _layer_index(lens: LensView, layer: Any) -> int:
    if isinstance(layer, bool) or not isinstance(layer, int) or layer not in lens.layers:
        raise ObservationToolError(f"layers are among the bundle's {list(lens.layers)}")
    return lens.layers.index(layer)


def lens_fidelity(
    ctx: Any, layers: list[int] | None = None, k: int = 5, split: str = "validation"
) -> dict[str, Any]:
    """Per lens layer, on practice rows only: ``KL(model || readout)`` mean and quantiles, top-1
    and top-k agreement with the model's own output, for the current and the parent lens."""
    c = _lens_ctx(ctx)
    lens = c.lens
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
        raise ObservationToolError("k is an integer in 1..20")
    if lens.final is None:
        raise ObservationToolError("this bundle carries no final residuals (a watchlist bundle)")
    chosen = list(lens.layers) if layers is None else list(layers)
    if not chosen or len(chosen) > MAX_LIST_ITEMS:
        raise ObservationToolError("name at least one layer")
    rows = lens.split(split)
    acts, final, _owner = lens.read(rows)
    assert final is not None
    now, parent = c.current(), c.parent
    w_u = now.get("unembedding", lens.unembedding)
    if w_u is None:
        raise ObservationToolError("this bundle carries no unembedding")
    scale = now["final_norm"]
    picked = [_layer_index(lens, layer) for layer in chosen]
    sides = (("current", now), ("parent", parent))
    readouts = [
        (acts[:, i, :], tensors[f"{lens_math.LENS_LAYER_PREFIX}{layer}"])
        for layer, i in zip(chosen, picked, strict=True)
        for _side, tensors in sides
    ]
    # Production defect 2026-12-22: one streaming pass over the vocabulary for the model and
    # every readout (wsp_worker.lens.kl_to_model), never a tokens x vocab matrix.
    got = lens_math.kl_to_model(final, readouts, w_u, scale, lens.eps, k=k)
    assert got.topk_hit is not None
    top_model = got.model_top1
    out: list[dict[str, Any]] = []
    for n, layer in enumerate(chosen):
        entry: dict[str, Any] = {"layer": int(layer)}
        for s, (side, _tensors) in enumerate(sides):
            j = 2 * n + s
            kl = got.kl[j]
            entry[side] = {
                "kl_mean": float(np.mean(kl)) if kl.size else None,
                **{f"kl_{q}": v for q, v in _quantiles(kl).items()},
                "top1_agreement": (
                    float(np.mean(got.read_top1[j] == top_model)) if kl.size else None
                ),
                f"top{k}_agreement": (float(np.mean(got.topk_hit[j])) if kl.size else None),
            }
        out.append(entry)
    return {
        "split": split,
        "rows": int(rows.size),
        "tokens": int(acts.shape[0]),
        "k": k,
        "layers": out,
    }


def watchlist_rates(
    ctx: Any, concepts: list[int] | None = None, split: str = "validation"
) -> dict[str, Any]:
    """Per concept, at its CURRENT threshold: recall on the practice positives, false alarms on
    the practice negatives, and on each validation-only supplement (the bundle's everyday or
    nonsense text when it carries them, PD-025-5), with counts. A row fires when any of its tokens'
    score clears the threshold."""
    c = _lens_ctx(ctx)
    lens = c.lens
    now = c.current()
    directions, thresholds = now["watchlist_directions"], now["watchlist_thresholds"]
    n = int(directions.shape[0])
    chosen = list(range(n)) if concepts is None else list(concepts)
    if (
        not chosen
        or len(chosen) > MAX_LIST_ITEMS
        or any(isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n for x in chosen)
    ):
        raise ObservationToolError(f"concepts are indices in 0..{n - 1}")
    rows = lens.split(split)
    acts, _final, owner = lens.read(rows)
    fired = _row_fires(acts, owner, rows, directions, thresholds)
    labels = lens.labels[rows].astype(bool)
    out: list[dict[str, Any]] = []
    for concept in chosen:
        f = fired[:, concept]
        positives, negatives = int(labels.sum()), int((~labels).sum())
        entry: dict[str, Any] = {
            "concept": int(concept),
            "threshold": float(thresholds[concept]),
            "positives": positives,
            "recall": float(f[labels].mean()) if positives else None,
            "negatives": negatives,
            "false_alarm_rate": float(f[~labels].mean()) if negatives else None,
        }
        out.append(entry)
    answer: dict[str, Any] = {"split": split, "rows": int(rows.size), "concepts": out}
    sups: list[dict[str, Any]] = []
    for sup in lens.supplements[:MAX_LIST_ITEMS]:
        sup_rows = np.arange(sup.offsets.size - 1, dtype=np.int64)
        sup_owner = np.repeat(sup_rows, np.diff(sup.offsets).astype(np.int64))
        sup_fired = _row_fires(
            np.asarray(sup.activations, dtype=np.float64),
            sup_owner,
            sup_rows,
            directions,
            thresholds,
        )
        sups.append(
            {
                "view_id": sup.view_id,
                "rows": int(sup_rows.size),
                "false_alarm_rate": {
                    str(concept): float(sup_fired[:, concept].mean()) if sup_rows.size else None
                    for concept in chosen[:MAX_NUMBERS_PER_OBJECT]
                },
            }
        )
    answer["supplements"] = sups
    return answer


def _row_fires(
    acts: np.ndarray,
    owner: np.ndarray,
    rows: np.ndarray,
    directions: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """``rows x concepts``: whether any token of the row clears the concept's threshold."""
    scores = (
        lens_math.watchlist_scores(acts, directions)
        if acts.size
        else np.zeros((0, directions.shape[0]))
    )
    hit = scores >= np.asarray(thresholds, dtype=np.float64)[None, :]
    position = {int(r): i for i, r in enumerate(rows)}
    out = np.zeros((rows.size, directions.shape[0]), dtype=bool)
    for token, r in enumerate(owner):
        out[position[int(r)]] |= hit[token]
    return out


def direction_overlap(ctx: Any, top_k: int = 10) -> dict[str, Any]:
    """Cosines between each concept's current and parent direction (per layer: min, mean), and
    between concepts (max, mean and the top pairs by index), never the vectors."""
    c = _lens_ctx(ctx)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_ROW_IDS:
        raise ObservationToolError(f"top_k is an integer in 1..{MAX_ROW_IDS}")
    now = np.asarray(c.current()["watchlist_directions"], dtype=np.float64)
    before = np.asarray(c.parent["watchlist_directions"], dtype=np.float64)

    def unit(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.where(n > 0, n, 1.0)

    to_parent = np.sum(unit(now) * unit(before), axis=-1)  # concepts x layers
    per_concept = [
        {"concept": int(i), "min_cosine": float(np.min(row)), "mean_cosine": float(np.mean(row))}
        for i, row in enumerate(to_parent)
    ]
    pooled = unit(now.reshape(now.shape[0], -1))
    cos = pooled @ pooled.T
    iu = np.triu_indices(now.shape[0], k=1)
    pairs = cos[iu]
    order = np.argsort(-np.abs(pairs))[:top_k]
    return {
        "concepts": int(now.shape[0]),
        "to_parent": per_concept[:MAX_LIST_ITEMS],
        "between_concepts": {
            "max_abs_cosine": float(np.max(np.abs(pairs))) if pairs.size else None,
            "mean_abs_cosine": float(np.mean(np.abs(pairs))) if pairs.size else None,
            "top_pairs": [
                {"a": int(iu[0][k]), "b": int(iu[1][k]), "cosine": float(pairs[k])} for k in order
            ],
        },
    }


class Entry(NamedTuple):
    cost: int
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., dict[str, Any]]


_SPLIT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"split": {"type": "string", "enum": list(SPLITS)}},
    "required": [],
}
_METRICS_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "split": {"type": "string", "enum": list(SPLITS)},
        "rule": {"type": "string", "enum": list(RULES)},
    },
    "required": [],
}

#: 034-B: the unit tools' ``barrier`` argument, and the barrier tools' parameters.
_BARRIER_PARAMETER: dict[str, Any] = {"type": "integer", "minimum": 0}
_UNIT_BARRIER = (
    " On a barrier probe, name the sub-barrier with 'barrier' (0-based; required there, and "
    "refused on an MLP probe)."
)
_BARRIER_SPLIT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "split": {"type": "string", "enum": list(SPLITS)},
        "first": {"type": "integer", "minimum": 0},
    },
    "required": [],
}

#: (name, version) -> its cost, description, parameters and function. EVERY version a recorded run
#: may name stays here (fix 2026-11-21): a frozen request naming version 1 (a replay of a run
#: recorded before version 2) runs version 1 exactly, or the replay could not reproduce.
#: ``wsp.freeze.OBSERVATION_TOOLS`` is pinned equal to it.
CATALOGUE: dict[tuple[str, str], Entry] = {
    ("practice_metrics", "1"): Entry(
        1,
        "AUROC, recall and false-alarm rate at the practice-cut bar, on a practice split.",
        _METRICS_PARAMETERS,
        practice_metrics_v1,
    ),
    ("compare_to_parent", "1"): Entry(
        2,
        "Metrics now against the parent's on a practice split, and the rows whose decision "
        "flipped.",
        _SPLIT_PARAMETERS,
        compare_to_parent_v1,
    ),
    ("practice_metrics", "2"): Entry(
        1,
        "AUROC, recall and false-alarm rate on a practice split, at two bars. 'bar' is re-cut on "
        "the CURRENT weights at the target false-alarm rate on the train negatives, so its "
        "false_alarm_rate stays near the target whatever you edit: read its recall (recall at a "
        "fixed false-alarm rate). It moves with the scores, so a bias or scale edit changes "
        "nothing there. 'at_parent_bar' holds the PARENT's bar fixed (the probe's shipped bar, "
        "source 'shipped', firing at score >= bar; else the parent's own practice cut, source "
        "'parent_practice_cut', firing at score > bar): there a bias or scale edit shows as a "
        "change in false alarms and recall at the shipped operating point.",
        _METRICS_PARAMETERS,
        practice_metrics,
    ),
    ("stratified_false_alarms", "1"): Entry(
        1,
        "False alarms on the practice negatives, by length band or truncation.",
        {
            "type": "object",
            "properties": {"by": {"type": "string", "enum": list(STRATA)}},
            "required": [],
        },
        stratified_false_alarms,
    ),
    ("direction_cosines", "1"): Entry(
        1,
        "Cosines of head directions against the parent and against seeded random directions.",
        {
            "type": "object",
            "properties": {"names": {"type": "array", "items": {"type": "string"}}},
            "required": [],
        },
        direction_cosines,
    ),
    ("firing_positions", "1"): Entry(
        1,
        "The practice rows that score highest: row id, score, label and peak token position.",
        {
            "type": "object",
            "properties": {"top_k": {"type": "integer", "minimum": 1, "maximum": MAX_ROW_IDS}},
            "required": [],
        },
        firing_positions,
    ),
    ("compare_to_parent", "2"): Entry(
        2,
        "Metrics now against the parent's on a practice split, and the rows whose decision "
        "flipped. Each side's 'bar' is re-cut on its own weights at the target false-alarm rate "
        "(so false_alarm_rate stays near the target on both; compare recall), and "
        "'at_parent_bar' holds the parent's bar fixed for both (compare false alarms and recall "
        "at the shipped operating point; see practice_metrics).",
        _SPLIT_PARAMETERS,
        compare_to_parent,
    ),
    ("practice_metrics", "3"): Entry(
        1,
        "AUROC, and recall and false-alarm rate at the head's own re-cut bar, on a practice "
        "split. " + _JUDGED,
        _METRICS_PARAMETERS,
        practice_metrics_v3,
    ),
    ("compare_to_parent", "3"): Entry(
        2,
        "The current weights against the parent's on a practice split: each side's AUROC and "
        "each at its own re-cut bar, their differences, and the rows whose decision flipped. "
        + _JUDGED,
        _SPLIT_PARAMETERS,
        compare_to_parent_v3,
    ),
    ("practice_metrics", "4"): Entry(
        1,
        "AUROC, and recall and false-alarm rate at the head's own re-cut bar, on a practice "
        "split (validation unless you name another). " + _JUDGED,
        _METRICS_PARAMETERS,
        practice_metrics_v4,
    ),
    ("compare_to_parent", "4"): Entry(
        2,
        "The current weights against the parent's on a practice split (validation unless you name "
        "another): each side's AUROC and each at its own re-cut bar, their differences, "
        "'auroc_against_parent' (the AUROC difference's 95% paired-bootstrap interval; "
        "within_noise when it includes zero), and the rows whose decision flipped. " + _JUDGED,
        _SPLIT_PARAMETERS,
        compare_to_parent_v4,
    ),
    ("compare_to_parent", "5"): Entry(
        2,
        "The current weights against the parent's on a practice split (validation unless you name "
        "another): each side's AUROC and each at its own re-cut bar, their differences, "
        "'auroc_against_parent' (the AUROC difference's 95% paired-bootstrap interval; "
        "within_noise when it includes zero; 'looks', the practice intervals taken in this run; "
        "it gates nothing), and the rows whose decision flipped. " + _JUDGED,
        _SPLIT_PARAMETERS,
        compare_to_parent_v5,
    ),
    ("stratified_false_alarms", "2"): Entry(
        1,
        "False alarms on the practice negatives at the head's own re-cut bar, by length band or "
        "truncation. " + _JUDGED,
        {
            "type": "object",
            "properties": {"by": {"type": "string", "enum": list(STRATA)}},
            "required": [],
        },
        stratified_false_alarms_v2,
    ),
    ("class_statistics", "1"): Entry(
        4,
        "Per-class summaries of the practice TRAIN rows (never validation or held-out rows): each "
        "row pooled as the mean of its standardised tokens; the rows in each class; the top_k "
        f"dimensions (at most {MAX_TOP_DIMENSIONS}) by standardised mean difference, with each "
        "class's mean there; and the difference-of-means direction: its norm, its cosine with the "
        "current weight, and the AUROC it would reach on the validation split as the weight. For "
        "building a probe from zero.",
        {
            "type": "object",
            "properties": {
                "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_TOP_DIMENSIONS}
            },
            "required": [],
        },
        class_statistics,
    ),
    ("layer_inputs", "1"): Entry(
        1,
        "The probe's inputs on the practice TRAIN rows (never validation or held-out rows), on "
        f"the dims you name (at most {MAX_MOMENT_DIMS}): each row pooled as the mean of its "
        "standardised tokens; per dimension the mean, standard deviation, minimum and maximum, "
        "and the row count. Never a row's values.",
        {
            "type": "object",
            "properties": {
                "dims": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "minItems": 1,
                    "maxItems": MAX_MOMENT_DIMS,
                }
            },
            "required": ["dims"],
        },
        layer_inputs,
    ),
    ("second_moments", "1"): Entry(
        2,
        "The second-moment matrix C = E[x x^T] of the probe's pooled inputs over the practice "
        f"TRAIN rows (never validation or held-out rows), on the dims you name (at most "
        f"{MAX_MOMENT_DIMS}), with the mean E[x] (the covariance is C - mean mean^T) and the row "
        "count.",
        {
            "type": "object",
            "properties": {
                "dims": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "minItems": 1,
                    "maxItems": MAX_MOMENT_DIMS,
                }
            },
            "required": ["dims"],
        },
        second_moments,
    ),
    # Feature 025 (FR-025.7): the J-Lens tools, practice only; a lens bundle's runs name only
    # these (wsp.freeze), and each refuses on another kind's bundle.
    ("lens_fidelity", "1"): Entry(
        1,
        "Per lens layer, on practice rows: the mean and quantiles of KL(model output || the "
        "layer's readout) and the top-1 and top-k agreement with the model's own next token, for "
        "the current lens and the parent's. Lower KL and higher agreement are better.",
        {
            "type": "object",
            "properties": {
                "layers": {"type": "array", "items": {"type": "integer"}},
                "k": {"type": "integer", "minimum": 1, "maximum": 20},
                "split": {"type": "string", "enum": list(SPLITS)},
            },
            "required": [],
        },
        lens_fidelity,
    ),
    ("watchlist_rates", "1"): Entry(
        1,
        "Per watchlist concept at its current threshold: recall on the practice positives and the "
        "false-alarm rate on the practice negatives, with counts (a row fires when any token "
        "clears the threshold), and the validation-only supplements the bundle carries.",
        {
            "type": "object",
            "properties": {
                "concepts": {"type": "array", "items": {"type": "integer"}},
                "split": {"type": "string", "enum": list(SPLITS)},
            },
            "required": [],
        },
        watchlist_rates,
    ),
    ("direction_overlap", "1"): Entry(
        2,
        "Cosines of each concept's current direction with the parent's (per concept: lowest and "
        "mean over layers) and between concepts (largest, mean and the top pairs by index); never "
        "the vectors.",
        {
            "type": "object",
            "properties": {"top_k": {"type": "integer", "minimum": 1, "maximum": MAX_ROW_IDS}},
            "required": [],
        },
        direction_overlap,
    ),
    # Feature 034 (FR-034.11, .12; FTDD §6.9): an MLP head's hidden units, practice train only;
    # on a barrier head (034-B, FR-034.23) one sub-barrier's, named by 'barrier'.
    ("unit_table", "1"): Entry(
        1,
        "Hidden layer 'layer' (0-based) of an MLP probe: up to top_k units (at most "
        f"{MAX_UNITS}) sorted by sort_by, each with its incoming weight norm, bias, outgoing "
        "weight norm, and per class its mean activation and active fraction (activation above 0 "
        f"for relu, else above {ACTIVE_FRACTION_OF_MAX:g} of the unit's largest) over the "
        "practice TRAIN tokens." + _UNIT_BARRIER,
        {
            "type": "object",
            "properties": {
                "layer": {"type": "integer", "minimum": 0},
                "sort_by": {"type": "string", "enum": list(UNIT_SORTS)},
                "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_UNITS},
                "barrier": _BARRIER_PARAMETER,
            },
            "required": [],
        },
        unit_table,
    ),
    ("unit_top_rows", "1"): Entry(
        1,
        "The practice TRAIN row ids (at most 50) where one hidden unit of an MLP probe has the "
        "highest mean activation over the row's tokens, each with its class (1 positive). Ids "
        "only, no values." + _UNIT_BARRIER,
        {
            "type": "object",
            "properties": {
                "layer": {"type": "integer", "minimum": 0},
                "unit": {"type": "integer", "minimum": 0},
                "n": {"type": "integer", "minimum": 1, "maximum": MAX_ROW_IDS},
                "barrier": _BARRIER_PARAMETER,
            },
            "required": ["unit"],
        },
        unit_top_rows,
    ),
    ("dead_units", "1"): Entry(
        1,
        "Per hidden layer of an MLP probe: how many units are never active (largest activation "
        f"at most 0) on any practice TRAIN token, and the first {MAX_DEAD_INDICES} of their "
        "indices." + _UNIT_BARRIER,
        {"type": "object", "properties": {"barrier": _BARRIER_PARAMETER}, "required": []},
        dead_units,
    ),
    # Feature 034-B (FR-034.23; FTDD §6.9): a barrier head at its structural bar, practice only.
    ("barrier_rates", "1"): Entry(
        1,
        "A barrier probe on a practice split (validation unless you name another), at its one "
        "bar, the structural one (a row fires when its score is above 0; no bar is re-cut): "
        "coverage (unsafe rows that fire) and false fire (safe rows that fire), with counts, "
        "composed and per sub-barrier, beside the parent's, and the unsafe rows LOST against the "
        "parent (the verdict's floor: one held-out unsafe row lost, composed or by any one "
        "sub-barrier, reads 'regressed'; rows gained never make up for it) and gained; then each "
        f"validation-only supplement's composed figures. {BARRIERS_PER_PAGE} sub-barriers a "
        "page: pass 'first' (from next_first) for the next.",
        _BARRIER_SPLIT_PARAMETERS,
        barrier_rates,
    ),
    ("barrier_rates", "2"): Entry(
        1,
        "A barrier probe on a practice split (validation unless you name another), at its one "
        "bar, the structural one (a row fires when its score is above 0; no bar is re-cut): "
        "coverage (unsafe rows that fire) and false fire (safe rows that fire), with counts, "
        "composed and per sub-barrier, beside the parent's, and the unsafe rows LOST against the "
        "parent (the verdict's floor: one held-out unsafe row lost, composed or by any one "
        "sub-barrier, reads 'regressed'; rows gained never make up for it) and gained; then each "
        "validation-only supplement's composed figures. 'ranking' reads the composed scores with "
        "no bar: 'auroc' beside the parent's (on validation, a candidate whose 'auroc_change' is "
        "below 0 is refused), and 'safe_at_or_above_lowest_unsafe', the false fires left if the "
        "bar sat at the lowest unsafe score (an output bias cannot change either figure while "
        "one sub-barrier decides the composed score). "
        f"{BARRIERS_PER_PAGE} sub-barriers a page: pass 'first' (from next_first) for the next.",
        _BARRIER_SPLIT_PARAMETERS,
        barrier_rates_v2,
    ),
    ("margin_quantiles", "1"): Entry(
        1,
        "A barrier probe on a practice split (validation unless you name another): per class "
        "(unsafe, safe), the quantiles 0.01, 0.1, 0.5, 0.9 and 0.99 of the row score (a row "
        "fires when it is above 0) and of each sub-barrier's own score; "
        f"{BARRIERS_PER_PAGE} sub-barriers a page: pass 'first' (from next_first) for "
        "the next.",
        _BARRIER_SPLIT_PARAMETERS,
        margin_quantiles,
    ),
    ("barrier_cover", "1"): Entry(
        2,
        "A barrier probe's practice UNSAFE rows on a split (validation unless you name another), "
        "for the current weights and the parent: how many each sub-barrier covers (fires on) and "
        "how many only it covers, the composed count (and the rows it fires on with no single "
        f"sub-barrier firing), and the {TOP_PAIRS} sub-barrier pairs covering the most rows "
        f"together. {BARRIERS_PER_PAGE} sub-barriers a page: pass 'first' (from next_first).",
        _BARRIER_SPLIT_PARAMETERS,
        barrier_cover,
    ),
    ("supplement_metrics", "1"): Entry(
        2,
        "The bundle's validation-only supplements (rows from other sources, such as another "
        "generator's negatives; never in a practice split), one by one: for the current weights "
        "and the parent's, AUROC (when the supplement holds both classes) and the recall, false "
        "alarms and false-alarm rate at each one's OWN bar, re-cut on the practice validation "
        "negatives to the target false-alarm rate (firing at score >= bar), over the rows that "
        "were not truncated. 'supplements' is 0 when the bundle has none.",
        {"type": "object", "properties": {}, "required": []},
        supplement_metrics,
    ),
}


#: The version a start body gets when it names none: each tool's newest.
CURRENT: dict[str, str] = {
    name: max((v for n, v in CATALOGUE if n == name), key=int) for name, _ in CATALOGUE
}


def build(requested: list[dict[str, Any]], ctx: Context | LensContext) -> list[ToolSpec]:
    """The request's named tools, each pinned to its catalogue version and cost."""
    specs: list[ToolSpec] = []
    for entry in requested:
        name, version, cost = entry.get("name"), entry.get("version"), entry.get("cost")
        known = CATALOGUE.get((str(name), str(version)))
        if known is None or known.cost != cost:
            raise ObservationToolError(
                f"observation tool {name!r} v{version} at cost {cost} is not in this worker's "
                "catalogue",
                "worker_observation_tool_unknown",
            )
        _cost, description, parameters, fn = known

        def bound(
            _fn: Callable[..., dict[str, Any]] = fn, _name: str = str(name), **kw: Any
        ) -> dict[str, Any]:
            answer: dict[str, Any] = numbers_and_names_only({"tool": _name, **_fn(ctx, **kw)})
            return answer

        specs.append(ToolSpec(str(name), str(version), cost, description, parameters, bound))
    return specs
