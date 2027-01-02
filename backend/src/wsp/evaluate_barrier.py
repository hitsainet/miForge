"""The barrier branch of ``evaluate`` (feature 034-B; FR-034.21, .26 to .31, .34; FTDD 6.6, 6.7;
FTID 3.8; IC-8: its own module, so ``evaluate.judge`` gains one dispatch line, not a second body).

After ``evaluate``'s own checks (the contract, every head answered, the metric guard), a barrier
answer is checked again here (:func:`contract_problem`) and judged by
:func:`wsp.verdict.decide_barrier` with the objective of the run's FROZEN request:

1. every barrier-valued head (``parent``, ``candidate``, every control, ``baseline:barrier_refit``)
   carries the structural bar (source ``structural``, threshold the smallest positive float32, so a
   row fires iff s > 0); the comparators miWorkbench cuts at the candidate's operating point
   (``baseline:threshold_recut``, ``baseline:diff_of_means``; 071 FR-071.14) carry a
   ``calibration`` bar;
2. every ``eval`` set sent is answered (the floor reads each one, review 034-B R1), and every
   scored set carries the per-barrier figures for exactly the barrier-valued heads, with K
   per-barrier score lists of one score per row;
3. the counts miWorkbench reports equal miForge's recomputation from the scores
   (:func:`recompute`; ``scorer_metric_disagreement`` otherwise).

Any problem is ``unmeasured`` with its reason; the held-out use is still counted, as for every
answered ``unmeasured``. The verdict document gains the ``barrier`` block (FTDD 4.2) and
``primary_metric: barrier``.

The answer's per-set ``barrier`` map and its fields are the vendored scoring contract's
``BarrierHeadFigures`` (``covered``, ``false_fires``, ``unsafe_rows``, ``safe_rows``,
``per_barrier_covered``, ``per_barrier_scores``; re-vendored from miWorkbench main ``ca6e19399`` at
034 FTASKS 17.2); 071 withdrew the draft ``row_violation`` name.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Any

import numpy as np

from wsp import verdict
from wsp.weight_ops.barrier import STRUCTURAL, STRUCTURAL_THRESHOLD, barrier_count

#: The answer's reason codes (as ``evaluate``'s own).
CONTRACT_INVALID = "scorer_contract_invalid"
METRIC_DISAGREEMENT = "scorer_metric_disagreement"
#: The comparators miWorkbench cuts at the candidate's structural false-fire rate on the
#: calibration rows (071 FR-071.14): a ``calibration`` bar, never a structural one.
CALIBRATED = ("baseline:threshold_recut", "baseline:diff_of_means")
#: The held-out role a barrier's coverage is measured on (``wsp.bundles.COVERAGE_ROLE``).
COVERAGE_ROLE = "eval"
#: The counts each barrier-valued head carries per set, recomputed here from its scores.
FIGURES = ("covered", "false_fires", "unsafe_rows", "safe_rows", "per_barrier_covered")


def barrier_valued(label: str) -> bool:
    """Whether a head's scores are barrier values (structural bar, per-barrier scores)."""
    return label in ("parent", "candidate", "control", "baseline:barrier_refit") or (
        label.startswith("control:")
    )


def recompute(one: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """One scored set's figures, per barrier-valued head it reports, recomputed from its float32
    row scores, its labels and its per-barrier scores at the structural bar (s > 0)."""
    ys = np.asarray(one["labels"], dtype=np.int64)
    unsafe, safe = ys == 1, ys == 0
    out: dict[str, dict[str, Any]] = {}
    for label, figures in (one.get("barrier") or {}).items():
        fired = np.asarray(one["scores"][label], dtype=np.float32) > 0
        per = np.asarray(figures["per_barrier_scores"], dtype=np.float32) > 0
        out[label] = {
            "covered": int((fired & unsafe).sum()),
            "false_fires": int((fired & safe).sum()),
            "unsafe_rows": int(unsafe.sum()),
            "safe_rows": int(safe.sum()),
            "per_barrier_covered": [int(n) for n in (per & unsafe).sum(axis=1)],
        }
    return out


def _same(got: Any, want: Any) -> bool:
    """A reported count equals the recomputed one: integers, never floats, element by element."""
    if isinstance(want, list):
        return (
            isinstance(got, list)
            and len(got) == len(want)
            and all(type(g) is int and g == w for g, w in zip(got, want, strict=True))
        )
    return type(got) is int and got == want


def contract_problem(
    result: dict[str, Any], request: dict[str, Any], manifest: dict[str, Any]
) -> tuple[str, str] | None:
    """``None``, or ``(reason code, problem)`` for the first thing that makes a barrier answer
    unjudgeable (FTDD 6.6, in its order)."""
    k = barrier_count(manifest)
    labels = [str(h["label"]) for h in request["heads"]]
    valued = [label for label in labels if barrier_valued(label)]
    # Review 034-B R1: the floor reads every eval set (D26), so each one sent must be answered; an
    # answer that leaves one out would leave its lost rows unread.
    answered = {str(one["name"]) for one in result["sets"]}
    unanswered = [
        str(s["name"])
        for s in request["heldout_ref"]["sets"]
        if s.get("role") == COVERAGE_ROLE and str(s["name"]) not in answered
    ]
    if unanswered:
        return CONTRACT_INVALID, (
            f"eval set(s) {', '.join(unanswered)} sent and not answered: the coverage floor "
            "reads every eval set"
        )
    for one in result["sets"]:
        name = one["name"]
        for label in labels:
            bar = one["bars"][label]
            if barrier_valued(label) and (
                bar.get("source") != STRUCTURAL or bar.get("threshold") != STRUCTURAL_THRESHOLD
            ):
                return CONTRACT_INVALID, (
                    f"set {name}: head {label} is barrier-valued and its bar is "
                    f"{bar.get('source')} at {bar.get('threshold')}, not the structural bar"
                )
            if label in CALIBRATED and bar.get("source") != "calibration":
                return CONTRACT_INVALID, (
                    f"set {name}: {label} is cut at the candidate's operating point, so its bar "
                    f"is a calibration bar, not {bar.get('source')}"
                )
        if one["role"] == "calibration":
            continue
        figures = one.get("barrier")
        if not isinstance(figures, dict) or set(figures) != set(valued):
            return CONTRACT_INVALID, (
                f"set {name}: the barrier figures are not one per barrier-valued head sent"
            )
        rows = len(one["labels"])
        for label in valued:
            per = figures[label].get("per_barrier_scores")
            if not isinstance(per, list) or len(per) != k:
                return CONTRACT_INVALID, (
                    f"set {name}: head {label} does not carry the per-barrier scores of each of "
                    f"its K = {k} barriers"
                )
            for index, values in enumerate(per):
                if not isinstance(values, list) or len(values) != rows:
                    return CONTRACT_INVALID, (
                        f"set {name}: head {label}'s barrier {index} scores are not one per row"
                    )
    for one in result["sets"]:
        if one["role"] == "calibration":
            continue
        for label, want in recompute(one).items():
            got = one["barrier"][label]
            if not all(_same(got.get(key), want[key]) for key in FIGURES):
                return METRIC_DISAGREEMENT, f"first at {one['name']}:{label}"
    return None


def sets_of(
    result: dict[str, Any], groups: Callable[[dict[str, Any]], dict[str, Any]]
) -> list[Any]:
    """The scored sets as :class:`wsp.verdict.BarrierSet` (``groups`` reads a set's declared
    group key and ids, ``evaluate._groups``)."""
    return [
        verdict.BarrierSet(
            name=one["name"],
            role=one["role"],
            labels=np.asarray(one["labels"], dtype=np.int64),
            scores={
                label: np.asarray(values, dtype=np.float32)
                for label, values in one["scores"].items()
            },
            per_barrier={
                label: np.asarray(figures["per_barrier_scores"], dtype=np.float32)
                for label, figures in (one.get("barrier") or {}).items()
            },
            thresholds={label: bar["threshold"] for label, bar in one["bars"].items()},
            excluded_truncated=int(one["excluded"]["truncated"]),
            **groups(one),
        )
        for one in result["sets"]
        if one["role"] != "calibration"
    ]


def block(
    outcome: verdict.Outcome, manifest: dict[str, Any], patch_sha256: str | None
) -> dict[str, Any]:
    """The verdict's ``barrier`` block (FTDD 4.2; the run schema's ``BarrierBlock``): the decided
    objective, counts and floors, the bundle's bar, merge and kappa, and the lineage the arm
    approval shows (G-B5). Counts only: no row id, score or text."""
    fn = (manifest.get("function") or {}).get("barrier") or {}
    return {
        "objective": outcome.barrier["objective"],
        "bar": {
            "source": STRUCTURAL,
            "delta": float(fn.get("delta", 0.0)),
            "threshold": STRUCTURAL_THRESHOLD,
        },
        "merge": str(fn.get("merge", "lse")),
        "kappa": float(fn["kappa"]),
        "k": int(outcome.barrier["k"]),
        "sets": list(outcome.barrier["sets"]),
        "floor_failed": list(outcome.barrier["floor_failed"]),
        "lineage": {
            "parent_probe_id": (manifest.get("identity") or {}).get("artifact_id"),
            "bundle_sha256": manifest["bundle_sha256"],
            "patch_sha256": patch_sha256,
        },
    }


def judge(
    result: dict[str, Any], m: Any, settings: Any, now: dt.datetime, doc: Callable[..., Any]
) -> tuple[dict[str, Any], list[tuple[str, list[float]]]]:
    """A barrier answer's verdict document and the candidate's per-set scores (FTDD 6.7).
    ``m`` is ``evaluate.Material``; ``doc(value, reasons, metrics_agree)`` its base document."""
    from wsp import evaluate

    manifest = m.bundle.manifest
    problem = contract_problem(result, m.request, manifest)
    if problem is not None:
        code, text = problem
        return doc("unmeasured", [code, text], False), []
    primary = list(m.request["primary_sets"])
    scored = [s for s in result["sets"] if s["role"] != "calibration"]
    outcome = verdict.decide_barrier(
        sets_of(result, evaluate._groups),
        primary,
        objective=str(m.run.request.get("barrier_objective")),
        k=barrier_count(manifest),
        changed_entries=int(m.candidate.changed_entries),
        seed=evaluate.bootstrap_seed(m.run.request_sha256),
        b=int(settings.wsp_bootstrap_b),
        min_per_class=int(settings.wsp_min_rows_per_class),
        min_false_alarm_rows=int(settings.wsp_min_false_alarm_rows),
        min_gain_pp=float(m.run.request.get("min_gain_pp") or 0.0),
    )
    document = doc(outcome.value, outcome.reasons, True)
    document["primary_metric"] = "barrier"
    document["guarded_comparisons"] = outcome.guarded_comparisons
    document["completeness"] = outcome.completeness
    if outcome.value in ("no_change", "unmeasured"):
        return document, []
    deltas = {p["name"]: p["deltas"] for p in outcome.per_set}
    document["per_set"] = [
        evaluate._set_verdict(s, s["name"] in primary, deltas.get(s["name"], []), outcome)
        for s in scored
    ]
    for entry in document["per_set"]:
        entry["resample_unit"] = outcome.resample_units.get(entry["name"], "row")
    document["barrier"] = block(outcome, manifest, m.candidate.patch_sha256)
    return document, [(s["name"], list(s["scores"]["candidate"])) for s in scored]
