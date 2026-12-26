"""``evaluate`` for the J-Lens kinds (feature 025, FR-025.11, FR-025.12; FTASKS 4.4).

The request (:func:`wsp.evaluate.build_jlens_request`) carries the candidate and a size-matched
random control as patches against the BUNDLE's tensors: the candidate is rebuilt from its stored
patch (P46) and re-expressed against the bundle, whatever its lineage, so miWorkbench applies it to
the tensors it shipped. The answer (``jlens_response`` of ``miworkbench-wsp-scoring-v1.json``) is
checked, then judged by the kind's verdict family (``KIND_SPECS[kind].verdict_family``):

- ``fidelity`` (``jlens_layers``): :func:`wsp.verdict.decide_fidelity`, decided by miWorkbench's
  gate checks; KL and top-1 agreement are reported as diagnostics only (PD-025-7 as amended
  2026-12-18). The document's ``primary_metric`` is ``fidelity`` and its ``fidelity`` block holds
  the per-set checks; ``per_set`` is empty (operator, 2026-12-19, run-contract revision 9).
- ``classifier`` (``jlens_watchlist``): judged like a probe (operator, 2026-12-19). The answer's
  watchlist figures carry, per labelled set, one score and one label per row. Each head's bar is
  cut from ITS OWN calibration-set negatives at the bundle's target false-alarm rate
  (:func:`cut_bar`, miWorkbench's ``calibrate`` restated); recall and false alarms at that bar,
  and AUROC, are computed here from the returned scores; :func:`wsp.verdict.decide` judges the
  candidate against the parent, the control and the watchlist baselines, with the probe family's
  primary metric (``auroc``) and its recall and false-alarm guards at the bar.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from wsp import verdict
from wsp.models import KIND_SPECS
from wsp.weight_ops.hashing import jcs_sha256
from wsp.weight_ops.tensor import Tensor

RESULT_KIND = "miworkbench.jlens-wsp-score-result/v1"
#: The bar's source in a watchlist verdict: cut by miForge from the calibration set's negatives.
BAR_SOURCE = "calibration_negatives"
DEFAULT_TARGET_FPR = 0.01


def family(bundle_kind: str) -> str:
    """The kind's verdict family (``KIND_SPECS``; never a branch on the kind's name)."""
    return KIND_SPECS[bundle_kind].verdict_family


def target_fpr(manifest: dict[str, Any]) -> float:
    """``operating_point.target_fpr``, else :data:`DEFAULT_TARGET_FPR` (the worker's reading)."""
    point = manifest.get("operating_point")
    value = point.get("target_fpr") if isinstance(point, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float) or not value:
        return DEFAULT_TARGET_FPR
    return float(value)


# ----------------------------------------------------------------------------- the request


def head_patch(
    bundle_heads: dict[str, Tensor],
    edited: dict[str, Tensor],
    *,
    bundle_sha256: str,
    created_by: dict[str, Any],
    created_at: str,
) -> dict[str, Any] | None:
    """``{manifest, edit_npz_b64}``: the patch taking the bundle's tensors to ``edited``, or
    ``None`` when ``edited`` is the bundle's."""
    from wsp.weight_ops.patch import build_patch

    built = build_patch(
        bundle_heads,
        {n: t for n, t in edited.items() if n in bundle_heads},
        bundle_base_sha256=bundle_sha256,
        parent={"kind": "bundle", "ref": bundle_sha256, "patch_sha256": None},
        parent_patch_sha256=None,
        created_by=created_by,
        created_at=created_at,
    )
    if built is None:
        return None
    return {
        "manifest": built.manifest,
        "edit_npz_b64": base64.b64encode(built.arrays).decode("ascii"),
    }


# ----------------------------------------------------------------------------- the checks


def contract_problem(result: dict[str, Any], request: dict[str, Any]) -> str | None:
    """``None``, or what makes a J-Lens answer not one this request can be judged on."""
    if result.get("kind") != RESULT_KIND:
        return "the answer is not a J-Lens score result"
    if result.get("bundle_kind") != request["bundle_kind"]:
        return "the answer is for another bundle kind"
    if result.get("bundle_sha256") != request["bundle_sha256"]:
        return "the answer is for another bundle"
    if result.get("heldout_ref_sha256") != jcs_sha256(request["heldout_ref"]):
        return "heldout_ref_sha256 is not the RFC 8785 digest of the heldout_ref sent"
    sent = {s["name"]: s for s in request["heldout_ref"]["sets"]}
    names = [s["name"] for s in result["sets"]]
    if len(set(names)) != len(names) or not set(names) <= set(sent):
        return "the answer names a set that was not sent, or one twice"
    labels = {h["label"] for h in request["heads"]}
    for one in result["sets"]:
        ref = sent[one["name"]]
        if one["row_ids_sha256"] != ref["row_ids_sha256"] or one["role"] != ref["role"]:
            return f"set {one['name']}: its row ids or role are not the bundle's"
        if set(one["heads"]) != labels:
            return f"set {one['name']}: heads are not one per head sent"
    return None


# ----------------------------------------------------------------------------- fidelity


def fidelity_sets(result: dict[str, Any]) -> list[verdict.FidelitySet]:
    """Each non-calibration set's heads: per-row KL and top-1 (the mean over the layers answered)
    and the checks per layer."""
    out: list[verdict.FidelitySet] = []
    for one in result["sets"]:
        if one["role"] == "calibration":
            continue
        heads: dict[str, verdict.FidelityHead] = {}
        for label, head in one["heads"].items():
            layers = head.get("layers") or []
            kl = [np.asarray(f["rows"]["kl_to_model"], dtype=np.float64) for f in layers]
            top1 = [np.asarray(f["rows"]["top1_agreement"], dtype=np.float64) for f in layers]
            sizes = {a.size for a in kl + top1}
            heads[label] = verdict.FidelityHead(
                label=label,
                kl=np.mean(kl, axis=0) if kl and len(sizes) == 1 else np.zeros(0),
                top1=np.mean(top1, axis=0) if top1 and len(sizes) == 1 else np.zeros(0),
                checks={
                    int(f["layer"]): {c["check"]: c["status"] for c in f["checks"]} for f in layers
                },
            )
        out.append(verdict.FidelitySet(one["name"], one["role"], heads))
    return out


def fidelity_block(
    outcome: verdict.Outcome, sets: list[verdict.FidelitySet], layers: list[int]
) -> dict[str, Any]:
    """The run document's ``fidelity`` block (run-contract revision 9)."""
    decided = {p["name"]: p for p in outcome.per_set}
    per_set = []
    for s in sets:
        p = decided.get(s.name)
        per_set.append(
            {
                "name": s.name,
                "role": s.role,
                "primary": p is not None,
                "checks": {
                    label: {
                        str(layer): {c: row.get(c, "not_run") for c in verdict.LENS_CHECKS}
                        for layer, row in sorted(head.checks.items())
                    }
                    for label, head in sorted(s.heads.items())
                },
                "failing_checks": (
                    p["failing_checks"]
                    if p is not None
                    else {
                        label: sum(
                            1 for row in h.checks.values() for v in row.values() if v == "fail"
                        )
                        for label, h in sorted(s.heads.items())
                    }
                ),
                "diagnostics": [] if p is None else p["deltas"],
            }
        )
    return {"layers": sorted(int(x) for x in layers), "per_set": per_set}


# ----------------------------------------------------------------------------- watchlist


def _figures(head: dict[str, Any]) -> dict[str, Any] | None:
    figures = head.get("watchlist")
    if not isinstance(figures, dict):
        return None
    if figures.get("scores") is None or figures.get("labels") is None:
        return None
    return figures


def watchlist_answer(
    result: dict[str, Any], manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """The answer re-expressed as the probe answer's sets (scores, labels, bars, metrics), so the
    probe path judges it; or ``(None, reason)`` when it cannot be. The bars are cut here, per
    head, from the calibration set's negatives."""
    fpr = target_fpr(manifest)
    calibration = [s for s in result["sets"] if s["role"] == "calibration"]
    if not calibration:
        return None, "watchlist_calibration_set_missing"
    bars: dict[str, dict[str, Any]] = {}
    for label, head in calibration[0]["heads"].items():
        figures = _figures(head)
        if figures is None:
            return None, f"watchlist_scores_missing:{calibration[0]['name']}:{label}"
        scores = np.asarray(figures["scores"], dtype=np.float32)
        ys = np.asarray(figures["labels"], dtype=np.int64)
        if scores.size != ys.size:
            return None, f"watchlist_rows_disagree:{calibration[0]['name']}:{label}"
        negatives = scores[ys == 0]
        threshold = cut_bar(negatives, fpr)
        fired = (
            np.zeros(negatives.size, dtype=bool)
            if threshold is None
            else negatives >= np.float32(threshold)
        )
        bars[label] = {
            "threshold": threshold,
            "source": BAR_SOURCE,
            "target_fpr": fpr,
            "realised_fpr": float(fired.mean()) if negatives.size else 0.0,
        }
    sets: list[dict[str, Any]] = []
    for one in result["sets"]:
        if one["role"] == "calibration":
            continue
        label_rows: np.ndarray | None = None
        scores_by: dict[str, list[float]] = {}
        for label, head in one["heads"].items():
            figures = _figures(head)
            if figures is None:
                return None, f"watchlist_scores_missing:{one['name']}:{label}"
            ys = np.asarray(figures["labels"], dtype=np.int64)
            if label_rows is None:
                label_rows = ys
            elif ys.shape != label_rows.shape or not np.array_equal(ys, label_rows):
                return None, f"watchlist_labels_disagree:{one['name']}:{label}"
            if len(figures["scores"]) != ys.size:
                return None, f"watchlist_rows_disagree:{one['name']}:{label}"
            scores_by[label] = [float(v) for v in figures["scores"]]
        if label_rows is None or set(scores_by) != set(bars):
            return None, f"watchlist_heads_disagree:{one['name']}"
        metrics = {
            label: _metrics(np.asarray(v, dtype=np.float32), label_rows, bars[label]["threshold"])
            for label, v in scores_by.items()
        }
        sets.append(
            {
                "name": one["name"],
                "role": one["role"],
                "rows": int(label_rows.size),
                "row_ids_sha256": one["row_ids_sha256"],
                "labels": [int(y) for y in label_rows],
                "scores": scores_by,
                "bars": bars,
                "metrics": metrics,
                "excluded": {"truncated": 0, "truncated_fired": dict.fromkeys(bars, 0)},
            }
        )
    return sets, None


def cut_bar(negative_scores: np.ndarray, fpr: float) -> float | None:
    """miWorkbench's ``calibrate``, restated (the worker's ``scoring.cut_bar``): the
    ``int(fpr * n)``-th highest negative score; a row fires at ``score >= bar``; ``None`` (fire on
    nothing) when the budget allows no false alarm."""
    s = np.sort(np.asarray(negative_scores, dtype=np.float64).reshape(-1))[::-1]
    allowed = int(fpr * s.size)
    if s.size == 0 or allowed <= 0:
        return None
    return float(s[allowed - 1])


def _metrics(scores: np.ndarray, ys: np.ndarray, threshold: float | None) -> dict[str, Any]:
    fires = (
        np.zeros(scores.size, dtype=bool) if threshold is None else scores >= np.float32(threshold)
    )
    positives, negatives = int((ys == 1).sum()), int((ys == 0).sum())
    return {
        "auroc": verdict.auroc(scores, ys),
        "recall_at_bar": float(fires[ys == 1].sum()) / positives if positives else None,
        "false_alarms_at_bar": int(fires[ys == 0].sum()),
        "positives": positives,
        "negatives": negatives,
    }


# ----------------------------------------------------------------------------- the verdict


def judge(
    result: dict[str, Any],
    request: dict[str, Any],
    manifest: dict[str, Any],
    *,
    changed_entries: int,
    seed: int,
    b: int,
    min_rows: int,
    min_false_alarm_rows: int,
    doc: Callable[[str, list[str], bool], dict[str, Any]],
    set_verdict: Callable[..., dict[str, Any]],
    edited_layers: Sequence[int] | None = None,
) -> tuple[dict[str, Any], list[tuple[str, list[float]]]]:
    """A J-Lens answer's verdict document and the candidate's per-set scores (watchlist only).
    ``edited_layers``: the lens layers the candidate's patch edits (``jlens_layers`` is judged on
    exactly those; operator, 2026-12-23)."""
    problem = contract_problem(result, request)
    if problem is not None:
        return doc("unmeasured", ["scorer_contract_invalid", problem], False), []
    primary = list(request["primary_sets"])
    kind = request["bundle_kind"]
    if family(kind) == "fidelity":
        sets = fidelity_sets(result)
        layers = [int(x) for x in manifest["identity"].get("layers") or []]
        outcome = verdict.decide_fidelity(
            sets,
            primary,
            changed_entries=changed_entries,
            seed=seed,
            layers=layers,
            edited_layers=edited_layers,
            b=b,
            min_rows=min_rows,
        )
        document = doc(outcome.value, outcome.reasons, True)
        document["primary_metric"] = "fidelity"
        document["guarded_comparisons"] = outcome.guarded_comparisons
        document["completeness"] = outcome.completeness
        document["per_set"] = []
        document["fidelity"] = fidelity_block(outcome, sets, layers)
        return document, []
    scored, reason = watchlist_answer(result, manifest)
    if scored is None:
        assert reason is not None
        return doc("unmeasured", [reason], True), []
    heldout = [
        verdict.HeldoutSet(
            name=s["name"],
            role=s["role"],
            labels=np.asarray(s["labels"], dtype=np.int64),
            heads={
                label: verdict.Head(
                    label=label,
                    scores=np.asarray(values, dtype=np.float32),
                    threshold=s["bars"][label]["threshold"],
                    metrics=s["metrics"][label],
                )
                for label, values in s["scores"].items()
            },
        )
        for s in scored
    ]
    outcome = verdict.decide(
        heldout,
        primary,
        changed_entries=changed_entries,
        seed=seed,
        b=b,
        min_per_class=min_rows,
        min_false_alarm_rows=min_false_alarm_rows,
        bundle_kind=kind,
    )
    document = doc(outcome.value, outcome.reasons, True)
    document["guarded_comparisons"] = outcome.guarded_comparisons
    document["completeness"] = outcome.completeness
    deltas = {p["name"]: p["deltas"] for p in outcome.per_set}
    document["per_set"] = [
        set_verdict(s, s["name"] in primary, deltas.get(s["name"], []), outcome) for s in scored
    ]
    return document, [(s["name"], list(s["scores"]["candidate"])) for s in scored]
