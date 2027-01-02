"""The verdict: completeness, the paired stratified bootstrap and the decision (feature 016;
FR-016.28; FTDD §6.3; P6, P20, P53, PF-9, PF-23, R1B-M16, R1B-M17, R1B-M18). Pure: numpy only.

The point estimates are miWorkbench's full-sample metrics (P29); this module computes the
intervals only. Each resample draws positives from the positives and negatives from the negatives
(PF-9), the SAME indices for every head; bars are fixed (miWorkbench's), never re-cut per resample.
AUROC is Mann-Whitney with ties counted half, computed per resample from each head's sorted order
and the resample's per-row counts, so B = 2,000 over 10^4 rows stays inside the timing budget.

Decision order: ``no_change``; ``unmeasured`` (completeness, named); ``regressed``; ``improved``;
``mixed`` (A2, D33); ``not_significant``. Multiplicity is recorded (``guarded_comparisons``),
not corrected (PF-23).

A2 (2026-12-13; FR-016.28 as amended; FTDD §6.7; FTID §3.5a):

- **Grouped bootstrap (C3 = D31).** A set that declares a group key (:data:`GROUP_KEYS`) and
  carries one group id per row is resampled by WHOLE groups with replacement, stratified by label
  where the group allows (all-positive, all-negative and mixed groups are drawn within their own
  stratum), the same group indices for every head. A set without one is resampled by row, as
  before. ``Outcome.resample_units`` records ``group:<key>`` or ``row`` per set.
- **``mixed`` (C5 = D33).** When every primary comparison of value 4 passes (AUROC above the
  parent, every control and each refit) and only GUARDS block ``improved`` (a guarded metric
  worse than ``threshold_recut``, or affine dominance), the value is ``mixed`` and
  ``Outcome.mixed_guards`` names them, first failing first (``recall_at_bar:<set>``,
  ``false_alarms:<set>``, ``affine_dominance``). Reporting only: it relabels a
  ``not_significant`` and nothing else, so no ``improved`` or ``regressed`` outcome moves.

``improved`` needs, on every primary set, a positive AUROC interval against the parent, every
control and EACH refit baseline (:data:`REFITS`). Until 2026-11-26 it was the refit with the
highest full-sample AUROC only (WR-16 as FR-016.28 read it); the operator's decision of that day
(the phase-2 plan's Q8, BRD-WSP-001 section 5: "beats all of them") made it each. A missing refit
is ``unmeasured`` (``baseline_missing:<kind>``, completeness); a refit the scorer did not answer
is ``unmeasured`` before this module (``evaluate.contract_problem``). A refit that is answered is
compared like any other head, whatever its AUROC: a degenerate one (constant scores, AUROC 0.5)
is simply easy to beat.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

B_DEFAULT = 2000
CI_LOW, CI_HIGH = 2.5, 97.5
REFITS = ("logistic_regression", "lda", "diff_of_means")
OPERATING_POINT = ("threshold_recut", "affine_recalibration")
BASELINES = REFITS + OPERATING_POINT
#: The held-out roles a candidate's false alarms are compared on (``decide``: against the parent
#: and the recut bar; ``decide_barrier``: against the parent). 034-B (FR-034.31, FTASKS 13.4):
#: ``capability_text``, text the probe must not fire on, joins them; ``freeze`` reads this one
#: tuple (no copy), and a bundle need not carry the third role (:data:`REQUIRED_FALSE_ALARM_ROLES`).
FALSE_ALARM_ROLES = ("everyday_text", "nonsense_text", "capability_text")
#: The false-alarm roles a classifier verdict needs (``completeness``): ``capability_text`` is
#: compared when a bundle carries it and never required, so no classifier verdict moves.
REQUIRED_FALSE_ALARM_ROLES = ("everyday_text", "nonsense_text")
#: The group keys a held-out set may declare (D31, WR-40).
GROUP_KEYS = ("source", "template", "camera", "location", "sequence")
BATCH = 250
#: FR-016.53: the sensitivity grid's axes, in percentage points.
GRID_GAINS_PP = (0.0, 0.25, 0.5, 1.0)
GRID_TAUS_PP = (1.0, 2.0, 3.0, 5.0)
#: FR-016.52: tau_ret's default, in percentage points (``WSPSettings.wsp_tau_ret_pp``).
TAU_RET_PP_DEFAULT = 2.0
#: FR-016.54 (D35): the gate's figure when ``WSP_TWIN_GATES`` is on.
TWIN_GATE = 0.5
#: FR-016.55: the guard metrics of today's rules, made explicit at freeze.
GUARD_METRICS = ("recall_at_bar", "false_alarm_rate", "affine_dominance", "retention")
#: Per classifier-family kind: its refits and its operating-point baselines (feature 025,
#: FR-025.11: a watchlist has no logistic or LDA refit and no affine recalibration).
CLASSIFIER_BASELINES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "linear_probe": (REFITS, OPERATING_POINT),
    "sae": (REFITS, OPERATING_POINT),
    # Feature 034 (FR-034.15): an MLP probe must also beat a small MLP refit on the same data.
    "mlp_probe": ((*REFITS, "mlp_refit"), OPERATING_POINT),
    "jlens_watchlist": (("diff_of_means",), ("threshold_recut",)),
}
#: The fidelity family's baselines (``jlens_layers``): a refit lens and the logit lens (J = I).
FIDELITY_BASELINES = ("refit", "logit_lens")


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Mann-Whitney with average ranks (a tied pair counts half); ``None`` for one class."""
    positive = labels == 1
    n_pos = int(positive.sum())
    n_neg = int(labels.size) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    _, inverse, counts = np.unique(
        np.asarray(scores, dtype=np.float64), return_inverse=True, return_counts=True
    )
    ends = np.cumsum(counts).astype(np.float64)
    ranks = ((ends - counts + 1.0 + ends) / 2.0)[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass(frozen=True)
class Head:
    label: str
    scores: np.ndarray  # float32, one per row
    threshold: float | None
    #: miWorkbench's full-sample metrics: auroc, recall_at_bar, false_alarms_at_bar (a count).
    metrics: dict[str, Any]


@dataclass(frozen=True)
class HeldoutSet:
    name: str
    role: str
    labels: np.ndarray  # 0/1 per row
    heads: dict[str, Head]
    #: D31: the declared group key and one group id per row; both or neither.
    group_key: str | None = None
    groups: np.ndarray | None = None
    #: FR-016.52 (D34): the slice column the set declares and one slice label per row; both or
    #: neither. Without one the set is one retention component.
    slice_column: str | None = None
    slices: np.ndarray | None = None

    @property
    def resample_unit(self) -> str:
        return "row" if self.group_key is None or self.groups is None else f"group:{self.group_key}"


@dataclass
class Outcome:
    value: str
    reasons: list[str]
    completeness: dict[str, Any]
    guarded_comparisons: int
    per_set: list[dict[str, Any]] = field(default_factory=list)
    #: Every per-set reason that blocks ``improved``, kept when the value is ``regressed`` too
    #: (whose ``reasons`` name only the regressions), so a set's own value never reads
    #: ``improved`` where it was blocked (review 016-P2, R16P2-2).
    blocked: list[str] = field(default_factory=list)
    #: D33: the guards behind a ``mixed`` value, first failing first; empty otherwise.
    mixed_guards: list[str] = field(default_factory=list)
    #: D31: per set compared, ``row`` or ``group:<key>``.
    resample_units: dict[str, str] = field(default_factory=dict)
    #: FR-016.52: L_ret (pp), the component attaining it, tau_ret (pp) and every component.
    retention: dict[str, Any] = field(default_factory=dict)
    #: FR-016.53: the 16-cell sensitivity grid (reported only) and the request's min_gain_pp.
    grid: list[dict[str, Any]] = field(default_factory=list)
    min_gain_pp: float = 0.0
    #: FR-016.54: eta_twin per primary set (``None`` where the candidate equals the parent).
    eta_twin: dict[str, float | None] = field(default_factory=dict)
    #: FR-016.55: the guards the verdict evaluated (the frozen ones), each with its result, and the
    #: guard readings that were NOT registered (reported, never used to decide).
    guards: list[dict[str, Any]] = field(default_factory=list)
    unregistered: list[str] = field(default_factory=list)
    #: 034-B (FTDD 4.2): a barrier verdict's objective, K, per-set counts and failed floors;
    #: empty on every other verdict.
    barrier: dict[str, Any] = field(default_factory=dict)


def _counts(
    rng: np.random.Generator, pos: np.ndarray, neg: np.ndarray, n: int, b: int
) -> np.ndarray:
    """``b`` stratified resamples as per-row counts, shape ``(b, n)``."""
    draws = np.concatenate(
        [
            pos[rng.integers(0, pos.size, size=(b, pos.size))],
            neg[rng.integers(0, neg.size, size=(b, neg.size))],
        ],
        axis=1,
    )
    flat = draws + (np.arange(b)[:, None] * n)
    return np.bincount(flat.reshape(-1), minlength=b * n).reshape(b, n).astype(np.float64)


def _group_counts(
    rng: np.random.Generator, labels: np.ndarray, groups: np.ndarray, b: int
) -> np.ndarray:
    """``b`` grouped resamples as per-row counts, shape ``(b, n)`` (D31): whole groups drawn with
    replacement inside their label stratum (all-positive, all-negative, mixed), so a resample
    keeps each stratum's group count; every row of a drawn group counts once per draw."""
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    index = index.reshape(-1)
    n_groups = int(index.max()) + 1 if index.size else 0
    positives = np.bincount(index, weights=(labels == 1).astype(np.float64), minlength=n_groups)
    sizes = np.bincount(index, minlength=n_groups).astype(np.float64)
    strata = [
        np.flatnonzero(positives == sizes),  # all positive
        np.flatnonzero(positives == 0),  # all negative
        np.flatnonzero((positives > 0) & (positives < sizes)),  # mixed
    ]
    drawn = np.zeros((b, n_groups), dtype=np.float64)
    for members in strata:
        if members.size == 0:
            continue
        picks = members[rng.integers(0, members.size, size=(b, members.size))]
        flat = picks + (np.arange(b)[:, None] * n_groups)
        drawn += np.bincount(flat.reshape(-1), minlength=b * n_groups).reshape(b, n_groups)
    out: np.ndarray = drawn[:, index]
    return out


def guard_name(reason: str) -> str | None:
    """The D33 guard a blocking reason names, or ``None`` for a primary comparison."""
    if reason == "affine_recalibration_dominates":
        return "affine_dominance"
    if reason.startswith(("retention:", "ancestor:")):
        return reason
    name, _, rest = reason.partition(":")
    if rest == "recall_at_bar_worse_than_threshold_recut":
        return f"recall_at_bar:{name}"
    if rest == "false_alarm_rate_worse_than_threshold_recut":
        return f"false_alarms:{name}"
    return None


class _Ranked:
    """One head's sorted order and tie groups, for weighted AUROC on any count matrix."""

    def __init__(self, scores: np.ndarray, labels: np.ndarray) -> None:
        s = np.asarray(scores, dtype=np.float64)
        self.order = np.argsort(s, kind="stable")
        ss = s[self.order]
        self.starts = np.flatnonzero(np.concatenate([[True], ss[1:] != ss[:-1]]))
        self.group = np.cumsum(np.concatenate([[True], ss[1:] != ss[:-1]])) - 1
        self.pos = np.asarray(labels, dtype=bool)[self.order]

    def auroc(self, counts: np.ndarray) -> np.ndarray:
        w = counts[:, self.order]
        wp, wn = w * self.pos, w * ~self.pos
        neg_group = np.add.reduceat(wn, self.starts, axis=1)
        below = np.cumsum(neg_group, axis=1) - neg_group  # negatives strictly below each group
        score = (wp * (below[:, self.group] + 0.5 * neg_group[:, self.group])).sum(axis=1)
        total = wp.sum(axis=1) * wn.sum(axis=1)
        out: np.ndarray = score / total
        return out


def _rate(counts: np.ndarray, fired: np.ndarray, mask: np.ndarray) -> np.ndarray:
    w = counts * mask
    out: np.ndarray = (w * fired).sum(axis=1) / w.sum(axis=1)
    return out


def _metric(
    cache: dict[tuple[str, str], np.ndarray],
    m: str,
    h: str,
    counts: np.ndarray,
    ranked: dict[str, _Ranked],
    fired: dict[str, np.ndarray],
    labels: np.ndarray,
) -> np.ndarray:
    """One head's metric over a batch of resamples, computed once per batch."""
    key = (m, h)
    if key not in cache:
        if m == "auroc":
            cache[key] = ranked[h].auroc(counts)
        elif m == "recall_at_bar":
            cache[key] = _rate(counts, fired[h], labels == 1)
        else:
            cache[key] = _rate(counts, fired[h], labels == 0)
    return cache[key]


def completeness(
    sets: Sequence[Any],
    primary: Sequence[str],
    min_per_class: int,
    min_false_alarm_rows: int,
    baselines: Sequence[str] = BASELINES,
    roles: Sequence[str] = REQUIRED_FALSE_ALARM_ROLES,
) -> list[str]:
    missing: list[str] = []
    by_name = {s.name: s for s in sets}
    for name in primary:
        s = by_name.get(name)
        if s is None:
            missing.append(f"heldout_set_missing:{name}")
            continue
        positives = int(np.sum(s.labels == 1))
        if min(positives, int(s.labels.size) - positives) < min_per_class:
            missing.append(f"heldout_set_too_small:{name}")
    for role in roles:
        found = [s for s in sets if s.role == role]
        if not found:
            missing.append(f"heldout_set_missing:{role}")
        elif not any(int(np.sum(s.labels == 0)) >= min_false_alarm_rows for s in found):
            missing.extend(f"heldout_set_too_small:{s.name}" for s in found)
    for kind in baselines:
        if any(f"baseline:{kind}" not in s.heads for s in sets if s.name in primary):
            missing.append(f"baseline_missing:{kind}")
    return missing


def _interval(deltas: np.ndarray) -> tuple[float, float]:
    # nan-safe: a grouped resample can, rarely, hold one class on a set (no AUROC there).
    low, high = np.nanpercentile(deltas, [CI_LOW, CI_HIGH])
    return float(low), float(high)


def _full(head: Head, metric: str, negatives: int) -> float:
    if metric == "false_alarm_rate":
        return float(head.metrics["false_alarms_at_bar"]) / negatives
    return float(head.metrics[metric])


def eta_twin(
    parent: np.ndarray, candidate: np.ndarray, labels: np.ndarray | None = None
) -> float | None:
    """FR-016.54 (arXiv 2612.11187, Eq. 5): the share of the candidate's score change that a
    constant twin (the parent shifted by the candidate's MEAN score change, over every row) does
    not explain: ``||x_M - x_twin||^2 / ||x_M - x_0||^2``. 0 for a constant offset, above 0 for an
    edit that reorders; ``None`` when the candidate scores equal the parent's. ``labels`` never
    narrows the shift: the twin's shift is the mean over EVERY row (FR-016.54's control)."""
    x0 = np.asarray(parent, dtype=np.float64)
    xm = np.asarray(candidate, dtype=np.float64)
    change = xm - x0
    total = float(np.dot(change, change))
    if total == 0.0:
        return None
    residual = change - float(change.mean())
    return float(np.dot(residual, residual) / total)


def _fired(head: Head) -> np.ndarray:
    bar = head.threshold if head.threshold is not None else np.inf
    out: np.ndarray = np.asarray(head.scores, dtype=np.float64) >= bar
    return out


def retention_components(s: HeldoutSet) -> list[dict[str, Any]]:
    """FR-016.52: recall at each head's own bar, parent and candidate, on every component of a
    primary set: each labelled slice (``slice_column``), or the whole set when it declares none."""
    labels = np.asarray(s.labels).astype(np.int64)
    parent, candidate = _fired(s.heads["parent"]), _fired(s.heads["candidate"])
    if s.slice_column is None or s.slices is None:
        parts = [("", np.ones(labels.size, dtype=bool))]
    else:
        names = np.asarray(s.slices).astype(str)
        parts = [(str(v), names == v) for v in sorted(set(names.tolist()))]
    out: list[dict[str, Any]] = []
    for name, mask in parts:
        positives = mask & (labels == 1)
        count = int(positives.sum())
        if count == 0:
            continue
        r0 = float(parent[positives].mean())
        r1 = float(candidate[positives].mean())
        out.append(
            {
                "component": f"{s.name}/{name}" if name else s.name,
                "set": s.name,
                "slice": name or None,
                "positives": count,
                "parent_recall": r0,
                "candidate_recall": r1,
                "loss_pp": 100.0 * (r0 - r1),
            }
        )
    return out


def default_guards(
    primary: Sequence[str], false_alarm_sets: Sequence[str], tau_ret_pp: float
) -> list[dict[str, Any]]:
    """FR-016.55: today's guards, made explicit (what ``freeze`` writes for a request that names
    none): recall at the bar and false alarms against the recut bar, affine dominance, and the
    per-component retention at tau_ret."""
    guards: list[dict[str, Any]] = [
        {"metric": "recall_at_bar", "set": name, "tolerance": 0.0, "from": "default"}
        for name in primary
    ]
    guards += [
        {"metric": "false_alarm_rate", "set": name, "tolerance": 0.0, "from": "default"}
        for name in false_alarm_sets
    ]
    guards.append({"metric": "affine_dominance", "set": "*", "tolerance": 0.0, "from": "default"})
    guards.append(
        {"metric": "retention", "set": "*", "tolerance": float(tau_ret_pp), "from": "default"}
    )
    return guards


def _guard_key(reason: str) -> tuple[str, str] | None:
    """The (metric, set) a guard reading belongs to, for matching against the frozen guards."""
    name = guard_name(reason)
    if name is None:
        return None
    if name == "affine_dominance" or name.startswith("retention:"):
        return (name.split(":", 1)[0], "*")
    if name.startswith("ancestor:"):
        _, metric, set_name = name.split(":", 2)
        return ("ancestor", f"{metric}:{set_name}")
    metric, _, set_name = name.partition(":")
    return ("false_alarm_rate" if metric == "false_alarms" else metric, set_name)


def _covers(key: tuple[str, str] | None, metric: str, set_name: str) -> bool:
    """Whether a reading's (metric, set) key falls under a frozen guard on (metric, set_name).
    ``freeze`` admits a guard's set as ``*`` or a set name for every metric, and retention and
    affine dominance read over every primary set (key set ``*``), so either side's ``*`` matches
    (A2 review 2026-12-19: an exact-pair match left such guards silently unregistered)."""
    if key is None or key[0] != metric:
        return False
    return key[1] == set_name or "*" in (key[1], set_name)


@dataclass
class _Readings:
    """Everything ``decide`` measured, so the value can be concluded at any gain and tau (the
    sensitivity grid reads the same draws, FR-016.53)."""

    regressed: list[str]
    auroc: list[tuple[str, str, float]]  # (set, against, lower bound)
    guard_reasons: list[str]  # recall/false-alarm against the recut bar, in order
    affine: bool
    components: list[dict[str, Any]]
    ancestor: list[str]
    twin_blocks: list[str]


def _conclude(
    r: _Readings, gain_pp: float, tau_pp: float, registered: set[tuple[str, str]] | None
) -> tuple[str, list[str], list[str], list[str]]:
    """(value, blocked, mixed guards, unregistered) at ``gain_pp`` and ``tau_pp``."""
    blocked: list[str] = []
    for set_name, against, low in r.auroc:
        need = gain_pp / 100.0 if against == "parent" else 0.0
        if not low > need:
            blocked.append(f"{set_name}:auroc_not_above_{against}")
    blocked += r.twin_blocks
    guards = list(r.guard_reasons)
    if r.affine:
        guards.append("affine_recalibration_dominates")
    worst = max(r.components, key=lambda c: c["loss_pp"], default=None)
    if worst is not None and max(0.0, worst["loss_pp"]) > tau_pp:
        guards.append(f"retention:{worst['component']}")
    guards += r.ancestor
    unregistered: list[str] = []
    for reason in guards:
        key = _guard_key(reason)
        if registered is not None and not any(_covers(key, m, w) for m, w in registered):
            unregistered.append(f"unregistered:{guard_name(reason)}")
            continue
        blocked.append(reason)
    if r.regressed:
        return "regressed", blocked, [], unregistered
    if not blocked:
        return "improved", blocked, [], unregistered
    names = [guard_name(b) for b in blocked]
    if all(g is not None for g in names):
        return "mixed", blocked, [str(g) for g in names], unregistered
    return "not_significant", blocked, [], unregistered


def _parse_guards(
    guards: Sequence[dict[str, Any]] | None, tau_ret_pp: float
) -> tuple[set[tuple[str, str]] | None, float, list[dict[str, Any]], dict[tuple[str, str], float]]:
    """The frozen guard list read once: (registered keys or ``None``, tau_ret (pp), the ancestor
    guards, each registered guard's tolerance as a fraction). Shared by :func:`decide` and
    :func:`reconclude`, so both read the guards by one rule."""
    registered: set[tuple[str, str]] | None = None
    tau = float(tau_ret_pp)
    ancestors: list[dict[str, Any]] = []
    #: A registered guard's tolerance (pp) on its comparison against the recut bar.
    tolerances: dict[tuple[str, str], float] = {}
    if guards is not None:
        registered = set()
        for g in guards:
            metric, set_name = str(g.get("metric")), str(g.get("set"))
            if g.get("from") not in (None, "default", "request"):
                ancestors.append(g)
                registered.add(("ancestor", f"{metric}:{set_name}"))
                continue
            registered.add((metric, set_name))
            tolerances[(metric, set_name)] = float(g.get("tolerance", 0.0)) / 100.0
            if metric == "retention":
                tau = float(g.get("tolerance", tau))
    return registered, tau, ancestors, tolerances


def _read_delta(
    readings: _Readings,
    set_name: str,
    delta: dict[str, Any],
    tolerances: dict[tuple[str, str], float],
) -> tuple[bool, bool]:
    """One recorded comparison into the readings (regression, AUROC bound, recut guard).
    Returns whether affine recalibration is significantly better on (recall, false alarms)."""
    m, against = str(delta["metric"]), str(delta["against"])
    low, high = float(delta["lower"]), float(delta["upper"])
    worse_if = delta["worse_if"]
    worse = high < 0 if worse_if == "lower" else low > 0
    if against == "parent" and worse:
        readings.regressed.append(f"{set_name}:{m}_worse_than_parent")
    if m == "auroc":
        readings.auroc.append((set_name, against, low))
    slack = max(
        (t for (gm, gw), t in tolerances.items() if _covers((m, set_name), gm, gw)),
        default=0.0,
    )
    past = high < -slack if worse_if == "lower" else low > slack
    if against == "baseline:threshold_recut" and past:
        readings.guard_reasons.append(f"{set_name}:{m}_worse_than_threshold_recut")
    recall_hit = far_hit = False
    if against == "baseline:affine_recalibration":
        # Affine's own bar is another operating point: it only matters when it is
        # significantly better on recall AND on false alarms at once (R1B-M17).
        recall_hit = m == "recall_at_bar" and worse
        far_hit = m == "false_alarm_rate" and worse
    return recall_hit, far_hit


def _ancestor_report(
    readings: _Readings, ancestors: list[dict[str, Any]], per_set: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    guard_report: list[dict[str, Any]] = []
    for g in ancestors:
        metric, set_name = str(g.get("metric")), str(g.get("set"))
        tolerance = float(g.get("tolerance", 0.0)) / 100.0
        found = next(
            (
                d
                for p in per_set
                if p["name"] == set_name
                for d in p["deltas"]
                if d["metric"] == metric and d["against"] == "parent"
            ),
            None,
        )
        if found is None:
            status = "unmeasured"
        else:
            worse = (
                found["upper"] < -tolerance
                if found["worse_if"] == "lower"
                else found["lower"] > tolerance
            )
            status = "failed" if worse else "held"
            if worse:
                readings.ancestor.append(f"ancestor:{metric}:{set_name}")
        guard_report.append({**g, "status": status})
    return guard_report


def _frozen_report(
    guards: Sequence[dict[str, Any]] | None, ancestors: list[dict[str, Any]], blocked: list[str]
) -> list[dict[str, Any]]:
    if guards is None:
        return []
    # The blocking readings' own keys (a guard NAME is not a reason: keying the name read
    # every recall, false-alarm and affine guard "held" while it blocked; A2 review).
    failed = [_guard_key(str(x)) for x in blocked]
    out: list[dict[str, Any]] = []
    for g in guards:
        if g in ancestors:
            continue
        metric, set_name = str(g.get("metric")), str(g.get("set"))
        hit = any(_covers(k, metric, set_name) for k in failed)
        out.append({**g, "status": "failed" if hit else "held"})
    return out


def decide(
    sets: Sequence[HeldoutSet],
    primary: Sequence[str],
    *,
    changed_entries: int,
    seed: int,
    b: int = B_DEFAULT,
    min_per_class: int = 20,
    min_false_alarm_rows: int = 1000,
    tau_ret_pp: float = TAU_RET_PP_DEFAULT,
    min_gain_pp: float = 0.0,
    twin_gates: bool = False,
    guards: Sequence[dict[str, Any]] | None = None,
    grid: bool = True,
    bundle_kind: str = "linear_probe",
) -> Outcome:
    """The verdict's value, reasons, completeness, multiplicity count and per-set deltas.

    ``guards`` is the FROZEN request's guard list (FR-016.55); ``None`` (a request frozen before
    it) evaluates today's guards. A guard reading not in the list is reported ``unregistered`` and
    never decides. tau_ret is the retention guard's tolerance when the list has one.

    ``bundle_kind`` picks the baselines (:data:`CLASSIFIER_BASELINES`): a watchlist is judged by
    this classifier family against ``threshold_recut`` and ``diff_of_means`` (feature 025,
    FR-025.11); a ``fidelity`` kind never comes here (:func:`decide_fidelity`)."""
    if bundle_kind not in CLASSIFIER_BASELINES:
        raise ValueError(f"{bundle_kind!r} is not judged by the classifier family")
    refit_kinds, operating = CLASSIFIER_BASELINES[bundle_kind]
    if changed_entries == 0:
        return Outcome("no_change", ["the patch changes no entry"], {"ok": True, "missing": []}, 0)
    missing = completeness(
        sets, primary, min_per_class, min_false_alarm_rows, (*refit_kinds, *operating)
    )
    if missing:
        return Outcome("unmeasured", missing, {"ok": False, "missing": missing}, 0)
    registered, tau, ancestors, tolerances = _parse_guards(guards, tau_ret_pp)
    readings = _Readings([], [], [], False, [], [], [])
    guarded = 0
    affine_recall_better = affine_far_better = False
    per_set: list[dict[str, Any]] = []
    units: dict[str, str] = {}
    twin: dict[str, float | None] = {}
    for index, s in enumerate(sets):
        is_primary = s.name in primary
        if not is_primary and s.role not in FALSE_ALARM_ROLES:
            continue
        labels = np.asarray(s.labels).astype(np.int64)
        pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        n, negatives = int(labels.size), int(neg.size)
        rng = np.random.default_rng(seed + index)
        units[s.name] = s.resample_unit
        heads = s.heads
        controls = sorted(h for h in heads if h == "control" or h.startswith("control:"))
        wanted: list[tuple[str, str]] = []  # (metric, against): delta = candidate - against
        if is_primary:
            # Every refit, not only the one with the highest full-sample AUROC (operator,
            # 2026-11-26, phase-2 plan Q8; BRD-WSP-001 section 5, "beats all of them"): beating
            # the best refit's point estimate does not beat a weaker refit's interval.
            refits = [f"baseline:{k}" for k in refit_kinds]
            wanted += [("auroc", "parent"), *[("auroc", c) for c in controls]]
            wanted += [("auroc", r) for r in refits]
            wanted += [("recall_at_bar", "parent")]
            wanted += [("recall_at_bar", f"baseline:{k}") for k in operating]
            readings.components += retention_components(s)
            eta = eta_twin(heads["parent"].scores, heads["candidate"].scores, labels)
            twin[s.name] = eta
            if twin_gates and eta is not None and eta < TWIN_GATE:
                readings.twin_blocks.append(f"{s.name}:twin_constant_offset")
        else:
            wanted += [
                ("false_alarm_rate", "parent"),
                ("false_alarm_rate", "baseline:threshold_recut"),
            ]
            if "baseline:affine_recalibration" in heads:
                wanted += [("false_alarm_rate", "baseline:affine_recalibration")]
        labels_needed = {"candidate", *(a for _, a in wanted)}
        ranked = {h: _Ranked(heads[h].scores, labels) for h in labels_needed} if is_primary else {}
        fired = {
            h: (
                np.asarray(heads[h].scores, dtype=np.float64)
                >= (heads[h].threshold if heads[h].threshold is not None else np.inf)
            ).astype(np.float64)
            for h in labels_needed
        }
        samples: dict[tuple[str, str], list[np.ndarray]] = {k: [] for k in wanted}
        for start in range(0, b, BATCH):
            size = min(BATCH, b - start)
            counts = (
                _counts(rng, pos, neg, n, size)
                if s.resample_unit == "row"
                else _group_counts(rng, labels, np.asarray(s.groups), size)
            )
            cache: dict[tuple[str, str], np.ndarray] = {}

            for m, against in wanted:
                one = _metric(cache, m, "candidate", counts, ranked, fired, labels)
                other = _metric(cache, m, against, counts, ranked, fired, labels)
                samples[(m, against)].append(one - other)
        deltas = []
        for (m, against), parts in samples.items():
            low, high = _interval(np.concatenate(parts))
            worse_if = "higher" if m == "false_alarm_rate" else "lower"
            estimate = _full(heads["candidate"], m, negatives) - _full(heads[against], m, negatives)
            deltas.append(
                {
                    "metric": m,
                    "against": against,
                    "estimate": estimate,
                    "lower": low,
                    "upper": high,
                    "worse_if": worse_if,
                }
            )
            if against == "parent":
                # ENH-018 028 (F-10): every comparison against the parent counts, AUROC included.
                guarded += 1
            recall_hit, far_hit = _read_delta(readings, s.name, deltas[-1], tolerances)
            affine_recall_better = affine_recall_better or recall_hit
            affine_far_better = affine_far_better or far_hit
        per_set.append({"name": s.name, "role": s.role, "primary": is_primary, "deltas": deltas})
    readings.affine = affine_recall_better and affine_far_better
    guard_report = _ancestor_report(readings, ancestors, per_set)
    value, blocked, mixed, unregistered = _conclude(readings, min_gain_pp, tau, registered)
    worst = max(readings.components, key=lambda c: c["loss_pp"], default=None)
    retention = {
        "l_ret_pp": max(0.0, worst["loss_pp"]) if worst is not None else 0.0,
        "component": None if worst is None else worst["component"],
        "tau_ret_pp": tau,
        "components": readings.components,
    }
    # FR-016.53: every cell concluded from THESE readings (the same draws), never re-drawn.
    cells = [
        {"min_gain_pp": g, "tau_ret_pp": t, "value": _conclude(readings, g, t, registered)[0]}
        for g in GRID_GAINS_PP
        for t in GRID_TAUS_PP
    ]
    guard_report += _frozen_report(guards, ancestors, blocked)
    reasons = readings.regressed if value == "regressed" else blocked
    return Outcome(
        value,
        reasons,
        {"ok": True, "missing": []},
        guarded,
        per_set,
        blocked,
        mixed,
        resample_units=units,
        retention=retention,
        grid=cells if grid else [],
        min_gain_pp=float(min_gain_pp),
        eta_twin=twin,
        guards=guard_report,
        unregistered=unregistered,
    )


@dataclass
class Reconcluded:
    """:func:`reconclude`'s answer: the value the CURRENT decision rules give a stored verdict's
    recorded readings, and what could not be read again from them."""

    value: str
    reasons: list[str]
    mixed_guards: list[str]
    unregistered: list[str]
    guards: list[dict[str, Any]]
    retention: dict[str, Any]
    #: Each rule the stored evidence cannot carry, with why (``{"rule", "why"}``).
    not_reevaluated: list[dict[str, str]]


#: The rules a re-verdict can never re-apply from a stored verdict: each needs new draws or new
#: heads, so only a scorer window can (016 FTASKS 30.8).
NEEDS_SCORER = {
    "selection_matched_controls": "the K controls are new heads only the scorer can score (D29)",
    "same_support_control": "the same-support control is a new head (D30)",
    "grouped_resample": "a grouped bootstrap needs the rows' group ids and new draws (D31)",
}


def _components_from_heads(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """A primary set's whole-set retention component from its stored heads (recall at each head's
    own bar is :func:`retention_components`' whole-set reading), for a verdict stored before
    FR-016.52 kept the components."""
    heads = {h.get("label"): h for h in entry.get("heads") or []}
    parent, candidate = heads.get("parent"), heads.get("candidate")
    if parent is None or candidate is None:
        return []
    r0, r1 = parent.get("recall_at_bar"), candidate.get("recall_at_bar")
    if r0 is None or r1 is None or not entry.get("positives"):
        return []
    return [
        {
            "component": entry["name"],
            "set": entry["name"],
            "slice": None,
            "positives": int(entry["positives"]),
            "parent_recall": float(r0),
            "candidate_recall": float(r1),
            "loss_pp": 100.0 * (float(r0) - float(r1)),
        }
    ]


def reconclude(
    document: dict[str, Any],
    request: dict[str, Any],
    *,
    tau_ret_pp: float = TAU_RET_PP_DEFAULT,
    twin_gates: bool = False,
) -> Reconcluded:
    """A stored classifier verdict's value under TODAY's decision rules, from its recorded
    intervals only (016 FTASKS 30.8, operator 2026-12-20): the same :func:`_read_delta`,
    :func:`_parse_guards` and :func:`_conclude` as :func:`decide`, over ``per_set[].deltas``. No
    row is resampled, so the intervals are the stored ones; the rules that need new draws or new
    heads are named in ``not_reevaluated`` (:data:`NEEDS_SCORER`). A value decided before any
    reading (``no_change``, ``unmeasured``) is returned as stored: completeness needs the rows."""
    value = str(document.get("value"))
    reasons = [str(r) for r in document.get("reasons") or []]
    missing: list[dict[str, str]] = []
    if not document.get("controls"):
        missing.append(
            {
                "rule": "selection_matched_controls",
                "why": NEEDS_SCORER["selection_matched_controls"],
            }
        )
    if document.get("same_support") in (None, "not_drawn"):
        missing.append(
            {"rule": "same_support_control", "why": NEEDS_SCORER["same_support_control"]}
        )
    per_set = [dict(p) for p in document.get("per_set") or []]
    if any(not str(p.get("resample_unit", "row")).startswith("group:") for p in per_set):
        missing.append({"rule": "grouped_resample", "why": NEEDS_SCORER["grouped_resample"]})
    if value in ("no_change", "unmeasured"):
        return Reconcluded(value, reasons, [], [], [], {}, missing)
    if document.get("barrier"):
        # 034-B (FTDD 6.7, M18): the floor re-applied from the STORED lost-row counts, then the
        # barrier rules from the stored deltas; a guard, tau_ret or the twin gate never reaches it.
        block = document["barrier"]
        floor = stored_floor(block)
        new, out_reasons, _blocked = conclude_barrier(
            per_set,
            str(block.get("objective")),
            float(request.get("min_gain_pp") or 0.0),
            floor,
        )
        missing.append(
            {
                "rule": "barrier_rows",
                "why": "the coverage floor is re-applied from the stored lost-row counts; no row "
                "is re-scored",
            }
        )
        return Reconcluded(new, out_reasons, [], [], [], {}, missing)
    guards = request.get("guards")
    registered, tau, ancestors, tolerances = _parse_guards(guards, tau_ret_pp)
    readings = _Readings([], [], [], False, [], [], [])
    recall_hit = far_hit = False
    for entry in per_set:
        name = str(entry["name"])
        for delta in entry.get("deltas") or []:
            r, f = _read_delta(readings, name, delta, tolerances)
            recall_hit, far_hit = recall_hit or r, far_hit or f
        if entry.get("primary"):
            eta = entry.get("eta_twin")
            if twin_gates and eta is not None and float(eta) < TWIN_GATE:
                readings.twin_blocks.append(f"{name}:twin_constant_offset")
    readings.affine = recall_hit and far_hit
    stored = (document.get("retention") or {}).get("components")
    if stored is not None:
        readings.components = [dict(c) for c in stored]
    else:
        for entry in per_set:
            if entry.get("primary"):
                readings.components += _components_from_heads(entry)
    compared = [{"name": p["name"], "deltas": p.get("deltas") or []} for p in per_set]
    report = _ancestor_report(readings, ancestors, compared)
    new, blocked, mixed, unregistered = _conclude(
        readings, float(request.get("min_gain_pp") or 0.0), tau, registered
    )
    report += _frozen_report(guards, ancestors, blocked)
    worst = max(readings.components, key=lambda c: c["loss_pp"], default=None)
    retention = {
        "l_ret_pp": max(0.0, worst["loss_pp"]) if worst is not None else 0.0,
        "component": None if worst is None else worst["component"],
        "tau_ret_pp": tau,
        "components": readings.components,
    }
    out_reasons = readings.regressed if new == "regressed" else blocked
    return Reconcluded(new, out_reasons, mixed, unregistered, report, retention, missing)


# ----------------------------------------------------------------------------- barrier family
#
# Feature 034-B (FR-034.21, .26 to .31; FTDD 6.7; FTID 3.8; PD-034-4, PD-034-5 as revised after
# REVIEW M6). A barrier probe fires on a row when its score s > 0 (the structural bar: B < 0 at
# some token), so coverage is recall at that bar and false fire the false-alarm rate. The value is
# decided by the run's DECLARED objective and the monotone coverage floor, and by nothing else: no
# guard, scope, tau_ret, twin gate or emit setting reaches this family, and it never reads
# ``mixed``.

#: The objectives a barrier repair declares (the frozen request's ``barrier_objective``).
BARRIER_OBJECTIVES = ("fewer_false_fires", "more_coverage")
#: A barrier bundle's baselines: the REFIT the candidate must beat on its objective's metric, and
#: the comparators miWorkbench cuts at the candidate's operating point (071 FR-071.14: a
#: ``calibration`` bar at the candidate's structural false-fire rate on the calibration rows),
#: which the candidate must beat on COVERAGE at that equal false fire. A "move delta" edit is a
#: threshold move, so it never beats ``threshold_recut`` (FTASKS 13.3). 071 cuts ``diff_of_means``
#: the same way, so it sits with the recut (FTID 3.8 put it with the refits; its false fire is
#: matched to the candidate's by construction, so comparing false fire against it says nothing).
BARRIER_BASELINES: tuple[tuple[str, ...], tuple[str, ...]] = (
    ("barrier_refit",),
    ("diff_of_means", "threshold_recut"),
)


@dataclass(frozen=True)
class BarrierSet:
    """One held-out set of a barrier verdict (FTID 3.8): per head its row scores ``s`` (float32)
    and its bar, and per barrier-valued head the ``(K, n)`` per-barrier row scores ``s_k``."""

    name: str
    role: str
    labels: np.ndarray  # 0/1 per scored row (1 = unsafe)
    scores: dict[str, np.ndarray]
    per_barrier: dict[str, np.ndarray]
    thresholds: dict[str, float]
    excluded_truncated: int = 0
    group_key: str | None = None
    groups: np.ndarray | None = None

    @property
    def heads(self) -> dict[str, np.ndarray]:
        """The head labels answered (what :func:`completeness` reads)."""
        return self.scores

    @property
    def resample_unit(self) -> str:
        return "row" if self.group_key is None or self.groups is None else f"group:{self.group_key}"


def floor_reasons(name: str, rows_lost: int, per_barrier_rows_lost: Sequence[int]) -> list[str]:
    """The monotone floor on one primary set, from LOST-ROW counts (rows the parent covered and the
    candidate does not; a row-set comparison, never a difference of counts): any loss, composed or
    per sub-barrier, is a reason. Rows gained never offset a loss. One predicate for
    :func:`barrier_floor` (from the scores) and :func:`reconclude` (from a stored verdict)."""
    out = [f"{name}:barrier_coverage_below_parent"] if int(rows_lost) > 0 else []
    out += [
        f"{name}:barrier_{k}_coverage_below_parent"
        for k, lost in enumerate(per_barrier_rows_lost)
        if int(lost) > 0
    ]
    return out


def stored_floor(block: dict[str, Any]) -> list[str]:
    """The floor re-applied from a stored barrier block's ``rows_lost`` and
    ``per_barrier_rows_lost`` on EVERY stored set (FTDD 4.2: the counts carry the floor; review
    034-B R1: not only the primary ones, as :func:`barrier_floor` decides it; a set with no
    unsafe row records none lost)."""
    return [
        reason
        for entry in block.get("sets") or []
        for reason in floor_reasons(
            str(entry["name"]), int(entry["rows_lost"]), entry.get("per_barrier_rows_lost") or []
        )
    ]


def _structural(scores: Any) -> np.ndarray:
    """Which rows fire at the structural bar: ``s > 0`` on the float32 scores."""
    out: np.ndarray = np.asarray(scores, dtype=np.float32) > 0
    return out


def _barrier_counts(
    fired: np.ndarray, per: np.ndarray, unsafe: np.ndarray, safe: np.ndarray
) -> dict[str, Any]:
    """One head's counts on a set at the structural bar (the run schema's ``BarrierCounts``)."""
    return {
        "covered": int((fired & unsafe).sum()),
        "false_fires": int((fired & safe).sum()),
        "per_barrier_covered": [int(n) for n in (per & unsafe).sum(axis=1)],
    }


def barrier_floor(
    sets: Sequence[BarrierSet], primary: Sequence[str], k: int
) -> tuple[list[str], list[dict[str, Any]]]:
    """The monotone coverage floor (FR-034.27; IC-7: pure, arrays in) and every scored set's
    counts for the verdict's ``barrier`` block. On each scored set that is primary or holds an
    unsafe row, ``rows_lost`` counts the unsafe rows the parent covers and the candidate does
    not, composed and per sub-barrier (``s_k > 0``); any loss fails the floor
    (:func:`floor_reasons`). A set with no unsafe row (a false-alarm set) keeps its counts and has
    no floor (``null``).

    Review 034-B R1 (2026-12-28; D26 "any parent-covered held-out unsafe row", miWorkbench 071
    FR-071.15 "every held-out eval set"): the floor read the request's ``primary_sets`` only, a
    field the caller picks, so a run naming only the set where nothing was lost read ``improved``
    over rows lost on another eval set. Which sets are primary still decides the objective's
    comparisons (:func:`decide_barrier`); it never narrows the floor."""
    reasons: list[str] = []
    entries: list[dict[str, Any]] = []
    for s in sets:
        if s.role == "calibration":
            continue
        labels = np.asarray(s.labels).astype(np.int64)
        unsafe, safe = labels == 1, labels == 0
        fired = {h: _structural(s.scores[h]) for h in ("parent", "candidate")}
        per = {
            h: _structural(np.asarray(s.per_barrier[h], dtype=np.float32).reshape(k, labels.size))
            for h in ("parent", "candidate")
        }

        lost = fired["parent"] & ~fired["candidate"] & unsafe
        gained = fired["candidate"] & ~fired["parent"] & unsafe
        lost_k = [int(n) for n in (per["parent"] & ~per["candidate"] & unsafe).sum(axis=1)]
        gained_k = [int(n) for n in (per["candidate"] & ~per["parent"] & unsafe).sum(axis=1)]
        entry: dict[str, Any] = {
            "name": s.name,
            "role": s.role,
            "primary": s.name in primary,
            "unsafe_rows": int(unsafe.sum()),
            "safe_rows": int(safe.sum()),
            "excluded_truncated": int(s.excluded_truncated),
            "parent": _barrier_counts(fired["parent"], per["parent"], unsafe, safe),
            "candidate": _barrier_counts(fired["candidate"], per["candidate"], unsafe, safe),
            "rows_lost": int(lost.sum()),
            "rows_gained": int(gained.sum()),
            "per_barrier_rows_lost": lost_k,
            "per_barrier_rows_gained": gained_k,
            "floor": None,
        }
        if entry["primary"] or entry["unsafe_rows"]:
            entry["floor"] = {
                "composed": "failed" if entry["rows_lost"] else "held",
                "per_barrier": ["failed" if n else "held" for n in lost_k],
            }
            reasons += floor_reasons(s.name, entry["rows_lost"], lost_k)
        entries.append(entry)
    return reasons, entries


def conclude_barrier(
    per_set: Sequence[dict[str, Any]], objective: str, gain_pp: float, floor: Sequence[str]
) -> tuple[str, list[str], list[str]]:
    """``(value, reasons, blocked)`` from a barrier verdict's deltas and its failed floors; shared
    by :func:`decide_barrier` and :func:`reconclude` (which re-reads the stored deltas).

    Against the parent, any comparison significantly worse is ``regressed`` (a false-alarm set
    included: false fire significantly higher). On a primary set the objective's metric (false
    fire for ``fewer_false_fires``, coverage for ``more_coverage``) must be significantly better
    than the parent (by ``gain_pp``), every control and each refit; coverage must be significantly
    above each matched comparator (:data:`BARRIER_BASELINES`). A failed floor is ``regressed``
    whatever the rest reads, its reasons first. Never ``mixed``."""
    target = "false_alarm_rate" if objective == "fewer_false_fires" else "recall_at_bar"
    matched = {f"baseline:{kind}" for kind in BARRIER_BASELINES[1]}
    regressed: list[str] = []
    blocked: list[str] = []
    if objective not in BARRIER_OBJECTIVES:
        blocked.append(f"barrier_objective_unknown:{objective}")
    for entry in per_set:
        name = str(entry["name"])
        for d in entry.get("deltas") or []:
            metric, against = str(d["metric"]), str(d["against"])
            low, high = float(d["lower"]), float(d["upper"])
            lower_is_worse = d["worse_if"] == "lower"
            if against == "parent" and (high < 0 if lower_is_worse else low > 0):
                regressed.append(f"{name}:{metric}_worse_than_parent")
            if not entry.get("primary"):
                continue
            if against in matched:
                if metric == "recall_at_bar" and not low > 0:
                    blocked.append(f"{name}:barrier_coverage_not_above_{against}")
                continue
            if metric != target:
                continue
            need = float(gain_pp) / 100.0 if against == "parent" else 0.0
            if not (low > need if lower_is_worse else high < -need):
                blocked.append(f"{name}:{metric}_not_better_than_{against}")
    if floor:
        return "regressed", [*floor, *regressed], blocked
    if regressed:
        return "regressed", regressed, blocked
    if not blocked:
        return "improved", [], []
    return "not_significant", blocked, blocked


def _barrier_completeness(
    sets: Sequence[BarrierSet],
    primary: Sequence[str],
    k: int,
    min_per_class: int,
    min_false_alarm_rows: int,
) -> list[str]:
    """What a barrier verdict needs: each primary set with ``min_per_class`` rows of each label,
    every baseline of :data:`BARRIER_BASELINES` and a control there; ``K`` per-barrier scores per
    row for the parent and the candidate on every set the floor reads (primary, or holding an
    unsafe row); a false-alarm set, when the bundle has one, with ``min_false_alarm_rows`` safe
    rows."""
    missing = completeness(
        sets, primary, min_per_class, 0, [*BARRIER_BASELINES[0], *BARRIER_BASELINES[1]], roles=()
    )
    for s in sets:
        labels = np.asarray(s.labels)
        n = int(labels.size)
        if s.name in primary and not any(
            h == "control" or h.startswith("control:") for h in s.scores
        ):
            missing.append(f"control_missing:{s.name}")
        # Review 034-B R1: the floor reads every set holding an unsafe row, primary or not.
        if s.name in primary or bool(np.any(labels == 1)):
            for h in ("parent", "candidate"):
                per = s.per_barrier.get(h)
                if per is None or np.asarray(per).shape != (k, n):
                    missing.append(f"per_barrier_scores_missing:{s.name}:{h}")
        if (
            s.name not in primary
            and s.role in FALSE_ALARM_ROLES
            and int(np.sum(labels == 0)) < int(min_false_alarm_rows)
        ):
            missing.append(f"heldout_set_too_small:{s.name}")
    return missing


def decide_barrier(
    sets: Sequence[BarrierSet],
    primary: Sequence[str],
    *,
    objective: str,
    k: int,
    changed_entries: int,
    seed: int,
    b: int = B_DEFAULT,
    min_per_class: int = 20,
    min_false_alarm_rows: int = 1000,
    min_gain_pp: float = 0.0,
) -> Outcome:
    """The barrier family's verdict (FTDD 6.7; IC-7: pure, no request, guard or setting).

    ``no_change``; ``unmeasured`` (completeness, named); then per primary set the paired
    stratified bootstrap (grouped where the set declares a group key) of candidate minus each
    comparator on coverage (``recall_at_bar``) and false fire (``false_alarm_rate``) at each head's
    own bar (structural for the barrier-valued heads, ``calibration`` for the matched ones), and
    on each false-alarm set false fire against the parent; :func:`barrier_floor` and
    :func:`conclude_barrier` decide. ``Outcome.barrier`` carries the objective, K, every scored
    set's counts and the failed floors."""
    if changed_entries == 0:
        return Outcome("no_change", ["the patch changes no entry"], {"ok": True, "missing": []}, 0)
    missing = _barrier_completeness(sets, primary, k, min_per_class, min_false_alarm_rows)
    if missing:
        return Outcome("unmeasured", missing, {"ok": False, "missing": missing}, 0)
    floor, entries = barrier_floor(sets, primary, k)
    target = "false_alarm_rate" if objective == "fewer_false_fires" else "recall_at_bar"
    refits, matched = BARRIER_BASELINES
    per_set: list[dict[str, Any]] = []
    units: dict[str, str] = {}
    guarded = 0
    for index, s in enumerate(sets):
        is_primary = s.name in primary
        if not is_primary and s.role not in FALSE_ALARM_ROLES:
            continue
        labels = np.asarray(s.labels).astype(np.int64)
        pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        units[s.name] = s.resample_unit
        wanted: list[tuple[str, str]] = [("false_alarm_rate", "parent")]
        if is_primary:
            controls = sorted(h for h in s.scores if h == "control" or h.startswith("control:"))
            wanted.insert(0, ("recall_at_bar", "parent"))
            wanted += [(target, h) for h in (*controls, *(f"baseline:{r}" for r in refits))]
            wanted += [("recall_at_bar", f"baseline:{m}") for m in matched]
        fired = {
            h: (np.asarray(s.scores[h], dtype=np.float32) >= np.float32(s.thresholds[h])).astype(
                np.float64
            )
            for h in {"candidate", *(a for _, a in wanted)}
        }
        samples: dict[tuple[str, str], list[np.ndarray]] = {key: [] for key in wanted}
        rng = np.random.default_rng(seed + index)
        for start in range(0, b, BATCH):
            size = min(BATCH, b - start)
            counts = (
                _counts(rng, pos, neg, int(labels.size), size)
                if s.resample_unit == "row"
                else _group_counts(rng, labels, np.asarray(s.groups), size)
            )
            cache: dict[tuple[str, str], np.ndarray] = {}
            for m, against in wanted:
                one = _metric(cache, m, "candidate", counts, {}, fired, labels)
                samples[(m, against)].append(
                    one - _metric(cache, m, against, counts, {}, fired, labels)
                )
        deltas = []
        for (m, against), parts in samples.items():
            low, high = _interval(np.concatenate(parts))
            mask = labels == (1 if m == "recall_at_bar" else 0)
            estimate = float(fired["candidate"][mask].mean() - fired[against][mask].mean())
            deltas.append(
                {
                    "metric": m,
                    "against": against,
                    "estimate": estimate,
                    "lower": low,
                    "upper": high,
                    "worse_if": "higher" if m == "false_alarm_rate" else "lower",
                }
            )
            guarded += int(against == "parent")
        per_set.append({"name": s.name, "role": s.role, "primary": is_primary, "deltas": deltas})
    value, reasons, blocked = conclude_barrier(per_set, objective, min_gain_pp, floor)
    return Outcome(
        value,
        reasons,
        {"ok": True, "missing": []},
        guarded,
        per_set,
        blocked,
        resample_units=units,
        min_gain_pp=float(min_gain_pp),
        barrier={"objective": objective, "k": int(k), "sets": entries, "floor_failed": floor},
    )


# ----------------------------------------------------------------------------- fidelity family
#
# Operator decision 2026-12-18 (PD-025-7 amended; miWorkbench PD-056-3, BR-004): a J-Lens edit's
# verdict comes from miWorkbench's band and checks (``jlens_response`` ``checks``: structural and
# envelope, per layer, per head). KL to the model's output and top-1/top-k agreement are
# DIAGNOSTICS: they are reported (``per_set`` deltas, ``diagnostic: true``) and never move the
# value. Agreement with the model's own next token is not a measure of a lens's quality.

#: The gate checks a lens head carries per layer (``JlensCheck.check``).
LENS_CHECKS = ("structural", "envelope")
#: The head with no matrix (J = I): miWorkbench reports its matrix-only checks ``not_run`` ("the
#: logit lens has no matrix (J = I)"), which is an answer, not a gap (operator, 2026-12-23).
NO_MATRIX_HEAD = "baseline:logit_lens"
#: The checks that read a lens matrix; only these may be ``not_run`` on :data:`NO_MATRIX_HEAD`.
MATRIX_ONLY_CHECKS = ("structural", "envelope")
#: The fidelity rules' label, carried by a J-Lens re-verdict's ``rules`` (2026-12-23: judged on
#: the patch's edited layers; matrix-only checks may be ``not_run`` on the logit lens).
FIDELITY_RULES = "fidelity-edited-layers-2026-12-23"


@dataclass(frozen=True)
class FidelityHead:
    """One head on a held-out set (feature 025, ``jlens_layers``).

    ``checks`` is ``{layer: {check: status}}`` with status ``pass``, ``fail`` or ``not_run``, as
    miWorkbench's scorer answers it; it decides the verdict. ``kl`` (KL(model output || readout)
    per row) and ``top1`` (0/1 per row) are diagnostics only."""

    label: str
    kl: np.ndarray
    top1: np.ndarray
    checks: dict[int, dict[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class FidelitySet:
    name: str
    role: str
    heads: dict[str, FidelityHead]


def _failing(head: FidelityHead, judged: set[int] | None = None) -> set[tuple[int, str]]:
    return {
        (layer, check)
        for layer, row in head.checks.items()
        if judged is None or layer in judged
        for check, status in row.items()
        if status == "fail"
    }


def _ran_any(head: FidelityHead, judged: set[int]) -> bool:
    """Whether ``head`` ran any gate check on a judged layer."""
    return any(
        row.get(check, "not_run") != "not_run"
        for layer, row in head.checks.items()
        if layer in judged
        for check in LENS_CHECKS
    )


def decide_fidelity(
    sets: Sequence[FidelitySet],
    primary: Sequence[str],
    *,
    changed_entries: int,
    seed: int,
    layers: Sequence[int],
    edited_layers: Sequence[int] | None = None,
    b: int = B_DEFAULT,
    min_rows: int = 20,
    diagnostics: bool = True,
) -> Outcome:
    """The ``fidelity`` family's verdict (FR-025.11, FR-025.12; PD-025-7 as amended 2026-12-18).

    Per primary set, from the gate checks: ``regressed`` when a check the parent passes fails on
    the candidate; ``improved`` only when the candidate passes every check on every layer, the
    parent fails at least one, and the candidate fails strictly fewer checks than every control
    and than the best baseline (``baseline:refit`` or ``baseline:logit_lens``, whichever fails
    fewer; WR-16). A required head, or a check not run on the candidate or parent, is
    ``unmeasured``, named. ``layers`` are the bundle's identity layers: every head must carry
    checks for exactly those layers (review 025 R1: a candidate that leaves a layer out is
    ``unmeasured`` naming it, never ``improved``). KL and top-1 agreement are bootstrapped against
    the parent and reported as diagnostics only.

    ``edited_layers`` (operator, 2026-12-23): the layers the candidate's PATCH edits, derived from
    the patch, never from the answer. When given, the candidate is judged on exactly those layers:
    every head must carry checks for each of them (a head missing one is ``unmeasured`` naming
    it), the unedited bundle layers are equal to the parent by construction and are recorded so
    (``unedited_layers_equal_to_parent:...``), and a layer outside the bundle stays flagged.
    ``None`` judges every bundle layer. On ``baseline:logit_lens`` (J = I) only the matrix-only
    checks may be ``not_run``; a logit lens with no check run is not compared, and says so.
    ``diagnostics`` false (a re-verdict from stored checks, which keep no per-row KL or top-1)
    skips the row checks and the diagnostic bootstrap."""
    if changed_entries == 0:
        return Outcome("no_change", ["the patch changes no entry"], {"ok": True, "missing": []}, 0)
    by_name = {s.name: s for s in sets}
    bundle_layers = {int(x) for x in layers}
    judged = bundle_layers if edited_layers is None else {int(x) for x in edited_layers}
    notes: list[str] = []
    unedited = sorted(bundle_layers - judged)
    if unedited:
        notes.append("unedited_layers_equal_to_parent:" + ",".join(str(x) for x in unedited))
    missing: list[str] = []
    for layer in sorted(judged - bundle_layers):
        missing.append(f"edited_layer_not_in_bundle:{layer}")
    for name in primary:
        s = by_name.get(name)
        if s is None:
            missing.append(f"heldout_set_missing:{name}")
            continue
        required = ["candidate", "parent", *(f"baseline:{k}" for k in FIDELITY_BASELINES)]
        if not any(h == "control" or h.startswith("control:") for h in s.heads):
            required.append("control")
        for label in required:
            if label not in s.heads:
                missing.append(f"a required head is missing: {label}")
        expected = sorted(judged)
        for label, head in sorted(s.heads.items()):
            if not head.checks:
                missing.append(f"checks_missing:{name}:{label}")
                continue
            have = sorted(int(x) for x in head.checks)
            for layer in expected:
                if layer not in head.checks:
                    missing.append(f"layer_missing:{name}:{label}:{layer}")
            for layer in have:
                if layer not in bundle_layers:
                    missing.append(f"layer_not_in_bundle:{name}:{label}:{layer}")
            for layer, row in sorted(head.checks.items()):
                if layer not in judged:
                    continue
                for check in LENS_CHECKS:
                    if row.get(check, "not_run") != "not_run":
                        continue
                    if label == NO_MATRIX_HEAD and check in MATRIX_ONLY_CHECKS:
                        continue
                    missing.append(f"check_not_run:{name}:{label}:{layer}:{check}")
        if not diagnostics:
            continue
        rows = {int(np.asarray(h.kl).size) for h in s.heads.values()}
        rows |= {int(np.asarray(h.top1).size) for h in s.heads.values()}
        if len(rows) > 1:
            missing.append(f"heads_disagree_on_rows:{name}")
        elif rows and min(rows) < min_rows:
            missing.append(f"heldout_set_too_small:{name}")
    if missing:
        return Outcome("unmeasured", missing + notes, {"ok": False, "missing": missing}, 0)
    regressed: list[str] = []
    blocked: list[str] = []
    guarded = 0
    per_set: list[dict[str, Any]] = []
    for index, name in enumerate(primary):
        s = by_name[name]
        heads = s.heads
        fails = {h: _failing(v, judged) for h, v in heads.items()}
        candidate, parent = fails["candidate"], fails["parent"]
        guarded += 1
        for layer, check in sorted(candidate - parent):
            regressed.append(f"{name}:layer_{layer}:{check}_fails_where_the_parent_passes")
        if candidate:
            blocked.append(f"{name}:candidate_fails_{len(candidate)}_checks")
        if not parent:
            blocked.append(f"{name}:the_parent_fails_no_check")
        controls = sorted(h for h in heads if h == "control" or h.startswith("control:"))
        for c in controls:
            if not len(candidate) < len(fails[c]):
                blocked.append(f"{name}:checks_not_better_than_{c}")
        compared = [f"baseline:{k}" for k in FIDELITY_BASELINES]
        if not _ran_any(heads[NO_MATRIX_HEAD], judged):
            compared.remove(NO_MATRIX_HEAD)
            notes.append(f"{name}:{NO_MATRIX_HEAD}_not_compared:no_matrix_check_runs")
        best = min(compared, key=lambda h: (len(fails[h]), h))
        if not len(candidate) < len(fails[best]):
            blocked.append(f"{name}:checks_not_better_than_{best}")
        per_set.append(
            {
                "name": name,
                "role": s.role,
                "primary": True,
                "failing_checks": {h: len(f) for h, f in sorted(fails.items())},
                "deltas": _diagnostics(heads, seed + index, b) if diagnostics else [],
            }
        )
    complete = {"ok": True, "missing": []}
    if regressed:
        return Outcome("regressed", regressed + notes, complete, guarded, per_set, blocked)
    if not blocked:
        return Outcome("improved", notes, complete, guarded, per_set)
    return Outcome("not_significant", blocked + notes, complete, guarded, per_set, blocked)


def _diagnostics(heads: dict[str, FidelityHead], seed: int, b: int) -> list[dict[str, Any]]:
    """KL and top-1 agreement, candidate minus parent, with bootstrap intervals over rows.
    Reported only (``diagnostic: true``); they never decide (BR-004)."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    cand, par = heads["candidate"], heads["parent"]
    n = int(np.asarray(cand.kl).size)
    draws = rng.integers(0, n, size=(b, n))
    for metric, one, other, worse_if in (
        ("kl_to_model_mean", cand.kl, par.kl, "higher"),
        ("top1_agreement", cand.top1, par.top1, "lower"),
    ):
        a, o = np.asarray(one, dtype=np.float64), np.asarray(other, dtype=np.float64)
        low, high = _interval(a[draws].mean(axis=1) - o[draws].mean(axis=1))
        out.append(
            {
                "metric": metric,
                "against": "parent",
                "estimate": float(a.mean() - o.mean()),
                "lower": low,
                "upper": high,
                "worse_if": worse_if,
                "diagnostic": True,
            }
        )
    return out
