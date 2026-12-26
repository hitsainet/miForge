"""``evaluate``: a candidate's held-out verdict (feature 016; FR-016.26, .29, .33a, .34; FTDD §3.4,
§6.3; FTID §3.5; P7, P23, P24, P29, P46, P53, P56, P64, P65, P70, P71).

miWorkbench scores the heads miForge proposes on held-out rows miForge never sees; miForge checks
the answer and decides. In order:

1. The candidate and its run; a ``request_sha256`` that is not the run's is refused
   (``wsp_request_sha256_mismatch``). A verdict already stored for ``(candidate, request_sha256)``
   from a scorer ANSWER is returned as it is (idempotent, PF-12): no call, no count.
2. The heads (P46): ``candidate`` is REBUILT here as ``apply(patch, parent)`` from the stored
   patch, after the run's change limits are checked again (``wsp_change_limit_exceeded``, nothing
   sent); ``control`` is FR-016.27's seeded permutation of the same patch; ``parent`` and one
   ``baseline:<kind>`` per ``baselines_available`` entry go by LABEL only. No route takes a
   caller's tensors.
3. ``MIWORKBENCH_API_URL`` unset: ``unmeasured`` (``miworkbench_not_configured``), no HTTP call.
4. The call cap (PF-46): a held-out set already used ``WSP_SCORER_MAX_CALLS_PER_HELDOUT`` times
   refuses ``wsp_heldout_call_cap_reached`` with nothing sent.
5. ONE call (``clients.miworkbench.score``). Refusals by the BODY's code (P64): ``scorer_busy``
   refuses ``wsp_scorer_busy`` with nothing stored or counted; the budget's 409 is ``unmeasured``
   (``heldout_set_head_budget_exhausted:<set>``); anything else is ``scorer_unreachable``
   (a transport failure or a gateway's 502-504), ``scorer_contract_invalid`` or
   ``scorer_refused:<code>`` (``scorer_refused:http_<status>`` when the answer names no code).
6. The contract checks (``scorer_contract_invalid``): ``heldout_ref_sha256`` is the RFC 8785
   digest of the ``heldout_ref`` SENT (R3B-13), the sets and their ``row_ids_sha256`` are the
   bundle's, every head is answered, each head's bar is the same in every set, and
   ``excluded.truncated_fired`` holds one count per head sent, each from 0 to the set's
   ``excluded.truncated`` (F-2: the verdict records every head's count).
7. The metric guard (P29): every non-calibration set's metrics recomputed from exactly the
   returned float32 scores, labels and bars; counts exact, AUROC within 1e-12, else
   ``scorer_metric_disagreement``.
8. ``verdict.decide`` (completeness, the paired bootstrap, the decision).
9. ONE savepoint: the use counts (only for a call that came back with scores, FR-016.29), the
   verdict row with its run-document snapshot and ``run_sha256`` (FR-016.33a). A verdict from no
   answer (steps 3 and 5) is stored too, so it is addressable, but a later call REPLACES it: an
   outage never freezes a candidate as ``unmeasured``.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import hashlib
import json
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.errors import Refusal, refuse
from core.thresholds import MATH_FIX_VERSION
from wsp import edit_size, evaluate_jlens, lineage, reproduce, runs, verdict
from wsp.models import (
    JLENS_KINDS,
    WspBundle,
    WspCandidate,
    WspEvaluateRequest,
    WspHeldoutUse,
    WspRun,
    WspVerdict,
)
from wsp.settings import WSPSettings, get_wsp_settings
from wsp.weight_ops.hashing import jcs_bytes, jcs_sha256
from wsp.weight_ops.tensor import Tensor

OWNER = "miworkbench"
CONTRACT = "miworkbench-wsp-scoring-v1"
REQUEST_KIND = "miworkbench.wsp-score-request/v1"
AUROC_TOLERANCE = 1e-12


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def new_verdict_id() -> str:
    return f"wspv_{secrets.token_hex(6)}"


# ----------------------------------------------------------------------------- the request


def head_tensors(tensors: dict[str, Tensor]) -> list[dict[str, Any]]:
    """A head's tensors as the contract carries them: little-endian bytes, base64, and the
    tensor's own sha256 (the [wl] rule miWorkbench re-checks)."""
    out = []
    for name in sorted(tensors):
        t = tensors[name]
        raw = np.ascontiguousarray(t.bits).astype(t.bits.dtype.newbyteorder("<")).tobytes()
        out.append(
            {
                "name": name,
                "dtype": t.dtype,
                "shape": list(t.shape),
                "data_b64": base64.b64encode(raw).decode("ascii"),
                "sha256": t.sha256,
            }
        )
    return out


def build_request(
    run: WspRun,
    candidate: WspCandidate,
    manifest: dict[str, Any],
    edited: dict[str, Tensor],
    control: dict[str, Tensor],
    controls: list[tuple[str, dict[str, Tensor]]] | None = None,
) -> dict[str, Any]:
    """The score request (FTDD §3.4): tensors only on ``candidate`` and the control heads.

    ``controls`` (A2, D29/D30) are the selection-matched and same-support heads,
    ``(control:<n>, tensors)``, after the permuted ``control``. The whole request may hold more
    heads than one call admits: :func:`split_request` cuts it."""
    limits = run.request.get("change_limits") or {}
    heads: list[dict[str, Any]] = [
        {"label": "parent"},
        {"label": "candidate", "tensors": head_tensors(edited)},
        {"label": "control", "tensors": head_tensors(control)},
    ]
    heads += [
        {"label": f"baseline:{kind}"}
        for kind in manifest.get("baselines_available") or []
        if kind in verdict.BASELINES
    ]
    heads += [{"label": label, "tensors": head_tensors(t)} for label, t in controls or []]
    return {
        "kind": REQUEST_KIND,
        "bundle_id": manifest["bundle_id"],
        "bundle_sha256": manifest["bundle_sha256"],
        "run_ref": {
            "miforge_run_id": run.run_id,
            "patch_sha256": candidate.patch_sha256,
            "max_changed_entries": limits.get("max_changed_entries"),
        },
        "heldout_ref": manifest["heldout_ref"],
        "heads": heads,
        "primary_sets": list(run.request.get("primary_sets") or []),
    }


def split_request(request: dict[str, Any], cap: int) -> list[dict[str, Any]]:
    """The calls one request takes under the scorer's per-call head cap (D29; FTDD §6.7): the
    first carries every head up to ``cap`` in order (parent, candidate, the permuted control,
    the baselines, then the control heads); each later call carries ``parent`` (no tensors, so it
    costs no head budget, and its scores pin every call to the same rows) and up to ``cap - 1``
    more control heads. Every head is sent exactly once, apart from ``parent``."""
    heads = request["heads"]
    if len(heads) <= cap:
        return [request]
    calls = [{**request, "heads": heads[:cap]}]
    rest = heads[cap:]
    for start in range(0, len(rest), cap - 1):
        calls.append({**request, "heads": [{"label": "parent"}, *rest[start : start + cap - 1]]})
    return calls


def merge_answers(answers: list[dict[str, Any]]) -> dict[str, Any] | str:
    """One answer from the answers to :func:`split_request`'s calls, or what makes them not one
    answer: every call must name the same sets, rows and labels, and score ``parent``
    identically (the same rows, in the same order)."""
    first = answers[0]
    if len(answers) == 1:
        return first
    merged = {**first, "sets": [dict(one) for one in first["sets"]]}
    by_name = {one["name"]: one for one in merged["sets"]}
    for later in answers[1:]:
        if later.get("heldout_ref_sha256") != first.get("heldout_ref_sha256"):
            return "the calls answered for different heldout_refs"
        if sorted(o["name"] for o in later["sets"]) != sorted(by_name):
            return "the calls answered different sets"
        for one in later["sets"]:
            into = by_name[one["name"]]
            if one["row_ids_sha256"] != into["row_ids_sha256"] or one.get("labels") != into.get(
                "labels"
            ):
                return f"set {one['name']}: the calls scored different rows"
            if one.get("scores") is not None and (one["scores"].get("parent") or None) != (
                (into.get("scores") or {}).get("parent") or None
            ):
                return f"set {one['name']}: the calls scored parent differently"
            for key in ("bars", "scores", "metrics"):
                if one.get(key) is not None:
                    into[key] = {**into[key], **one[key]}
            excluded = dict(into["excluded"])
            excluded["truncated_fired"] = {
                **excluded["truncated_fired"],
                **one["excluded"]["truncated_fired"],
            }
            into["excluded"] = excluded
    merged["call_ids"] = [str(a["call_id"]) for a in answers]
    return merged


#: Feature 025 (FR-025.11): the J-Lens scoring kind of ``miworkbench-wsp-scoring-v1.json``
#: (``jlens_request``, miWorkbench 056 FR-2).
JLENS_REQUEST_KIND = "miworkbench.jlens-wsp-score-request/v1"
#: The baselines each lens kind's scoring call names, so every answer holds every comparison.
JLENS_BASELINES: dict[str, tuple[str, ...]] = {
    "jlens_layers": ("refit", "logit_lens"),
    "jlens_watchlist": ("diff_of_means", "threshold_recut"),
}


def build_jlens_request(
    run: WspRun,
    candidate: WspCandidate,
    manifest: dict[str, Any],
    candidate_patch: dict[str, Any],
    control_patch: dict[str, Any],
) -> dict[str, Any]:
    """The J-Lens score request (FR-025.11): the parent, the candidate and a size-matched random
    control as patches (``{manifest, edit_npz_b64}``; the candidate's by
    ``patch_ref`` when stored) applied by miWorkbench to the bundle's
    tensors, and both of the kind's baselines."""
    kind = manifest["bundle_kind"]
    limits = run.request.get("change_limits") or {}
    heads: list[dict[str, Any]] = [
        {"label": "parent"},
        {"label": "candidate", "patch": candidate_patch},
        {"label": "control", "patch": control_patch},
        *({"label": f"baseline:{b}"} for b in JLENS_BASELINES[kind]),
    ]
    return {
        "kind": JLENS_REQUEST_KIND,
        "bundle_kind": kind,
        "bundle_id": manifest["bundle_id"],
        "bundle_sha256": manifest["bundle_sha256"],
        "run_ref": {
            "miforge_run_id": run.run_id,
            "patch_sha256": candidate.patch_sha256,
            "max_changed_entries": limits.get("max_changed_entries"),
        },
        "heldout_ref": manifest["heldout_ref"],
        "heads": heads,
        "primary_sets": list(run.request.get("primary_sets") or []),
    }


@dataclass(frozen=True)
class Material:
    """What ``evaluate`` sends, rebuilt from the stored patch (P46)."""

    run: WspRun
    candidate: WspCandidate
    bundle: WspBundle
    patch: dict[str, Any]
    edited: dict[str, Tensor]
    control_seed: int
    request: dict[str, Any]
    #: FR-016.27 (R1B-A8; review 016-P2, R16P2-4): the candidate's figures and the cast control's
    #: actual ones, which the verdict records beside each other.
    control_figures: dict[str, dict[str, Any]]
    #: A2 (D29, D30): one record per control (the permuted one, 2K selection-matched, the
    #: same-support one), the selection summary and whether the same-support control applied.
    controls: list[dict[str, Any]] = field(default_factory=list)
    control_selection: dict[str, Any] = field(default_factory=dict)
    same_support: str = "not_applicable"
    #: 2026-12-26: a re-score's ``{of_request_sha256, settings}``, written into its verdict.
    rescore: dict[str, Any] | None = None


class PracticeMeasure:
    """The editor's own evaluator on the bundle's practice rows (FR-016.2), for the control
    selection (D29): a head's RMS logit change against the parent over every practice row, and
    its practice-validation AUROC (the number FR-016.30's qualification reads)."""

    def __init__(self, settings: WSPSettings, bundle: WspBundle, parent: dict[str, Tensor]) -> None:
        from wsp.bundles import store_dir
        from wsp.weight_ops.practice import load_practice

        directory = store_dir(settings, bundle.bundle_sha256)
        paths = {f["role"]: directory / f["name"] for f in bundle.manifest["files"]}
        self.function = bundle.manifest["function"]
        self.practice = load_practice(paths, bundle.manifest["practice"])
        self.rows = np.arange(self.practice.offsets.size - 1)
        self.validation = np.flatnonzero(np.asarray(self.practice.validation_mask, dtype=bool))
        self.labels = np.asarray(self.practice.labels, dtype=np.int64)[self.validation]
        self.parent_scores = self._scores(parent)
        self.parent_auroc = verdict.auroc(self.parent_scores[self.validation], self.labels)

    def _scores(self, tensors: dict[str, Tensor]) -> np.ndarray:
        from wsp.weight_ops.evaluator import score_rows

        p = self.practice
        return np.asarray(
            score_rows(self.function, tensors, p.activations, p.offsets, self.rows),
            dtype=np.float64,
        )

    def __call__(self, tensors: dict[str, Tensor]) -> Any:
        from wsp.weight_ops.control import Measured

        scores = self._scores(tensors)
        diff = scores - self.parent_scores
        return Measured(
            rms_logit_change=float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
            practice_auroc=verdict.auroc(scores[self.validation], self.labels),
        )


def n_eval(run: WspRun) -> int:
    """The editor's evaluation budget N_eval (D29): the run's ``budgets.forward_passes`` (the
    observation-tool scorings it was given), or the whole ladder when it names none."""
    from wsp.weight_ops.control import LADDER

    passes = int(((run.request.get("budgets") or {}).get("forward_passes")) or 0)
    return passes if passes > 0 else len(LADDER)


def _control_record(
    label: str | None,
    n: int,
    seed: int,
    variant: str,
    selection: str,
    *,
    step: float | None = None,
    evaluations: int = 0,
    practice_auroc: float | None = None,
    rms_logit_change: float | None = None,
    pre: Any = None,
    post: Any = None,
    sized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "label": label,
        "n": n,
        "seed": seed,
        "variant": variant,
        "selection": selection,
        "step": step,
        "evaluations": evaluations,
        "practice_auroc": practice_auroc,
        "rms_logit_change": rms_logit_change,
        "pre_cast": None if pre is None else _figures(pre),
        "post_cast": None if post is None else {**_figures(post), **(sized or {})},
    }


def _control_figures(
    control: Any, base: dict[str, Tensor], edited: dict[str, Tensor], bundle: WspBundle
) -> dict[str, dict[str, Any]]:
    """FR-016.58: the candidate's and the cast control's figures, with the edit's size and
    location against the PARENT's values."""
    return {
        "candidate": {
            **_figures(control.candidate),
            **edit_size.size(base, edited, bundle.manifest),
        },
        "control_post_cast": {
            **_figures(control.post_cast),
            **edit_size.size(base, control.tensors, bundle.manifest),
        },
    }


def material(
    session: Session, settings: WSPSettings, candidate: WspCandidate, run: Any = None
) -> Material:
    """Rebuild the candidate from its stored patch, re-check the run's limits, build the controls
    and the request. Refuses before anything is sent. ``run`` is a re-score's view of the run
    (its request with the new settings); by default the candidate's run."""
    from wsp.weight_ops.control import (
        LADDER,
        random_control,
        same_support_control,
        selection_matched_controls,
    )
    from wsp.weight_ops.limits import check_limits

    if run is None:
        run = runs.get_run(session, candidate.run_id)
    bundle = session.get(WspBundle, run.bundle_sha256)
    if bundle is None or bundle.import_status != "imported":
        raise refuse("wsp_bundle_not_found", "The candidate's bundle is not stored.")
    patch, base, edited = lineage.rebuild(session, settings, candidate)
    runs.refuse_non_editable(bundle.manifest, patch)
    violations = check_limits(patch, run.request.get("change_limits") or {})
    if violations:
        raise refuse(
            "wsp_change_limit_exceeded",
            "The candidate's patch breaks its run's change limits, so it is not scored: "
            + "; ".join(v.detail for v in violations),
            candidate_id=candidate.candidate_id,
        )
    patched = [t["name"] for t in patch["tensors"]]
    sha = patch["content_sha256"]
    control = random_control(base, edited, patched, sha, 0)
    permuted = _control_record(
        "control",
        0,
        control.seed,
        "permuted",
        "selected",
        pre=control.pre_cast,
        post=control.post_cast,
        sized=edit_size.size(base, control.tensors, bundle.manifest),
    )
    if bundle.bundle_kind in JLENS_KINDS:
        # Feature 025 x A2 (batch 2026-12-19): a lens bundle has no probe practice rows, so the
        # D29 selection-matched and same-support controls (PracticeMeasure) do not apply; the
        # J-Lens request carries its one size-matched random control as a patch.
        request = _jlens_request(settings, run, candidate, bundle, patch, edited, base, control)
        return Material(
            run=run,
            candidate=candidate,
            bundle=bundle,
            patch=patch,
            edited=edited,
            control_seed=control.seed,
            request=request,
            control_figures=_control_figures(control, base, edited, bundle),
            controls=[permuted],
        )
    k = int(settings.wsp_control_directions)
    # D29: the same selection rule the editor's candidate passed (``runs.qualify``): its parent is
    # the zeroed bundle for a run that builds from zero.
    qualify_parent = (
        lineage.zeroed(bundle.manifest, base) if lineage.starts_zeroed(run.request) else base
    )
    measure = PracticeMeasure(settings, bundle, base)
    parent_auroc = (
        measure.parent_auroc if qualify_parent is base else measure(qualify_parent).practice_auroc
    )
    candidate_rms = measure({**base, **edited}).rms_logit_change
    budget = n_eval(run)
    matched = selection_matched_controls(
        base,
        edited,
        patched,
        sha,
        k=k,
        measure=lambda t: measure({**base, **t}),
        parent_auroc=parent_auroc,
        candidate_rms=candidate_rms,
        n_eval=budget,
    )
    forms = {t["name"]: t for t in patch["tensors"]}
    same = same_support_control(base, edited, patched, sha, 2 * k + 1, forms)
    heads: list[tuple[str, dict[str, Tensor]]] = [
        (str(c.label), {**base, **c.tensors}) for c in matched if c.tensors is not None
    ]
    records = [
        permuted,
        *(
            _control_record(
                c.label,
                c.n,
                c.seed,
                c.variant,
                c.selection,
                step=c.step,
                evaluations=c.evaluations,
                practice_auroc=c.practice_auroc,
                rms_logit_change=c.rms_logit_change,
                pre=c.pre_cast,
                post=c.post_cast,
                sized=(
                    None if c.tensors is None else edit_size.size(base, c.tensors, bundle.manifest)
                ),
            )
            for c in matched
        ),
    ]
    if same is not None:
        label = f"control:{2 * k + 1}"
        heads.append((label, {**base, **same.tensors}))
        records.append(
            _control_record(
                label,
                2 * k + 1,
                same.seed,
                "same_support",
                "selected",
                pre=same.pre_cast,
                post=same.post_cast,
                sized=edit_size.size(base, same.tensors, bundle.manifest),
            )
        )
    return Material(
        run=run,
        candidate=candidate,
        bundle=bundle,
        patch=patch,
        edited=edited,
        control_seed=control.seed,
        request=build_request(
            run, candidate, bundle.manifest, edited, {**base, **control.tensors}, heads
        ),
        control_figures=_control_figures(control, base, edited, bundle),
        controls=records,
        control_selection={
            "k": k,
            "ladder": list(LADDER),
            "n_eval": budget,
            "candidate_rms_logit_change": candidate_rms,
            "parent_practice_auroc": parent_auroc,
            "selected": sum(1 for c in matched if c.tensors is not None),
            "not_selected": sum(1 for c in matched if c.tensors is None),
        },
        same_support="applied" if same is not None else "not_applicable",
    )


def _jlens_request(
    settings: WSPSettings,
    run: WspRun,
    candidate: WspCandidate,
    bundle: WspBundle,
    patch: dict[str, Any],
    edited: dict[str, Tensor],
    base: dict[str, Tensor],
    control: Any,
) -> dict[str, Any]:
    """Feature 025 (FTASKS 4.4): the J-Lens request, its candidate and control as patches against
    the BUNDLE's tensors (``evaluate_jlens.head_patch``), whatever the candidate's lineage."""
    heads = lineage.bundle_heads(settings, bundle)
    made = {"created_by": patch["created_by"], "created_at": patch["created_at"]}
    sha = run.bundle_sha256
    candidate_patch = evaluate_jlens.head_patch(heads, edited, bundle_sha256=sha, **made)
    control_patch = evaluate_jlens.head_patch(
        heads, {**base, **control.tensors}, bundle_sha256=sha, **made
    )
    if candidate_patch is None or control_patch is None:
        raise refuse(
            "wsp_no_change",
            "The candidate (or its control) is the bundle's own tensors; there is nothing to "
            "score. Nothing was sent or counted.",
            candidate_id=candidate.candidate_id,
        )
    candidate_patch = _by_reference(settings, candidate, candidate_patch)
    return build_jlens_request(run, candidate, bundle.manifest, candidate_patch, control_patch)


def _by_reference(
    settings: WSPSettings, candidate: WspCandidate, built: dict[str, Any]
) -> dict[str, Any]:
    """Debt 2026-12-26 item 1: the candidate head's ``edit.npz`` goes by reference
    (``patch_ref{candidate_id, patch_sha256}``, miWorkbench fetches it from the candidate's
    patch-file route) when the stored file IS the bundle-relative patch, byte for byte; a
    candidate patched against another candidate keeps its rebuilt patch inline. The control,
    which has no stored file, always goes inline."""
    arrays = base64.b64decode(built["edit_npz_b64"])
    try:
        _, stored = lineage.stored_patch(settings, candidate)
    except Refusal:  # an unreadable stored file: send the bytes inline
        return built
    digest = hashlib.sha256(arrays).hexdigest()
    if hashlib.sha256(stored).hexdigest() != digest:
        return built
    return {
        "manifest": built["manifest"],
        "patch_ref": {"candidate_id": candidate.candidate_id, "patch_sha256": digest},
    }


def _figures(figures: Any) -> dict[str, Any]:
    return {"changed_entries": int(figures.changed_entries), "l2_delta": float(figures.l2_delta)}


# ----------------------------------------------------------------------------- the checks


def contract_problem(result: dict[str, Any], request: dict[str, Any]) -> str | None:
    """``None``, or what makes the answer not one this request can be judged on (P65)."""
    if result.get("bundle_sha256") != request["bundle_sha256"]:
        return "the answer is for another bundle"
    if result.get("heldout_ref_sha256") != jcs_sha256(request["heldout_ref"]):
        return "heldout_ref_sha256 is not the RFC 8785 digest of the heldout_ref sent"
    sent = {s["name"]: s for s in request["heldout_ref"]["sets"]}
    names = [s["name"] for s in result["sets"]]
    if len(set(names)) != len(names) or not set(names) <= set(sent):
        return "the answer names a set that was not sent, or one twice"
    labels = {h["label"] for h in request["heads"]}
    bars: dict[str, Any] = {}
    for one in result["sets"]:
        ref = sent[one["name"]]
        if one["row_ids_sha256"] != ref["row_ids_sha256"] or one["role"] != ref["role"]:
            return f"set {one['name']}: its row ids or role are not the bundle's"
        if set(one["bars"]) != labels:
            return f"set {one['name']}: bars are not one per head sent"
        for label, bar in one["bars"].items():
            if bars.setdefault(label, bar) != bar:
                return f"head {label}: its bar differs between sets"
        excluded = one["excluded"]
        if set(excluded["truncated_fired"]) != labels:
            return f"set {one['name']}: truncated_fired is not one count per head sent"
        if any(
            type(n) is not int or not 0 <= n <= excluded["truncated"]
            for n in excluded["truncated_fired"].values()
        ):
            return f"set {one['name']}: a truncated_fired count is outside 0..truncated"
        if one["role"] == "calibration":
            continue  # bars only (the contract's if/then makes scores, labels, metrics null)
        scores, metrics, ys = one.get("scores"), one.get("metrics"), one.get("labels")
        if scores is None or metrics is None or ys is None:
            return f"set {one['name']}: no scores, labels or metrics"
        if set(scores) != labels or set(metrics) != labels:
            return f"set {one['name']}: scores or metrics are not one per head sent"
        if any(len(v) != len(ys) for v in scores.values()):
            return f"set {one['name']}: a head has another number of scores than labels"
    return None


def metrics_disagree(result: dict[str, Any]) -> str | None:
    """The metric guard (P29, R1B-X3): ``None``, or the first set and head whose returned metrics
    are not what its own float32 scores, labels and bar give."""
    for one in result["sets"]:
        if one["role"] == "calibration":
            continue
        ys = np.asarray(one["labels"], dtype=np.int64)
        positives, negatives = int((ys == 1).sum()), int((ys == 0).sum())
        for label, values in one["scores"].items():
            scores = np.asarray(values, dtype=np.float32)
            threshold = one["bars"][label]["threshold"]
            fires = (
                np.zeros(scores.size, dtype=bool)
                if threshold is None
                else scores >= np.float32(threshold)
            )
            got = one["metrics"][label]
            false_alarms = int(fires[ys == 0].sum())
            recall = float(fires[ys == 1].sum()) / positives if positives else None
            expected_auroc = verdict.auroc(scores, ys)
            if (
                got["positives"] != positives
                or got["negatives"] != negatives
                or type(got["false_alarms_at_bar"]) is not int  # a COUNT, never a ratio
                or got["false_alarms_at_bar"] != false_alarms
                or got["recall_at_bar"] != recall
                or (got["auroc"] is None) != (expected_auroc is None)
                or (
                    expected_auroc is not None
                    and abs(float(got["auroc"]) - expected_auroc) > AUROC_TOLERANCE
                )
            ):
                return f"{one['name']}:{label}"
    return None


# ----------------------------------------------------------------------------- the document


def scores_sha256(values: Any) -> str:
    """P23: sha256 of the float32 little-endian scores in the scorer's row order."""
    return hashlib.sha256(np.asarray(values, dtype="<f4").tobytes()).hexdigest()


@dataclass
class Judged:
    """A verdict's document and the candidate's per-set scores to store beside it."""

    document: dict[str, Any]
    answered: bool
    candidate_scores: list[tuple[str, list[float]]] = field(default_factory=list)


def _base_document(
    value: str,
    reasons: list[str],
    *,
    request_sha256: str,
    control_seed: int,
    control_figures: dict[str, dict[str, Any]],
    settings: WSPSettings,
    call_id: str,
    metrics_agree: bool,
    now: dt.datetime,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "verdict_id": "",
        "value": value,
        "reasons": [r[:500] for r in reasons],
        "request_sha256": request_sha256,
        "statistic": "paired_bootstrap",
        "B": int(settings.wsp_bootstrap_b),
        "seed": bootstrap_seed(request_sha256),
        "ci": 0.95,
        "control_seed": control_seed,
        "control_figures": control_figures,
        "primary_metric": "auroc",
        "scorer": {
            "owner": OWNER,
            "contract": CONTRACT,
            "call_id": call_id,
            "metrics_agree": metrics_agree,
        },
        "guarded_comparisons": 0,
        "completeness": {"ok": False, "missing": []},
        "per_set": [],
        "evaluated_at": runs._iso(now),
    }
    if settings.wsp_emit_rules_version:
        # ENH-018 028 (12.3): every verdict written now, unmeasured ones included, is decided
        # under the corrected rules; consumers vendor the run schema that declares the key.
        document["rules_version"] = MATH_FIX_VERSION
    return document


def bootstrap_seed(request_sha256: str) -> int:
    """The bootstrap's seed, from the run's request digest, so a re-evaluation reproduces it."""
    return int(request_sha256[:8], 16)


def no_answer(reason: str, m: Material, settings: WSPSettings, now: dt.datetime) -> Judged:
    document = _base_document(
        "unmeasured",
        [reason],
        request_sha256=m.run.request_sha256,
        control_seed=m.control_seed,
        control_figures=m.control_figures,
        settings=settings,
        call_id="",
        metrics_agree=False,
        now=now,
    )
    _a2_fields(document, m)
    return Judged(document, answered=False)


def _a2_fields(document: dict[str, Any], m: Material) -> None:
    """A2 (D29-D33): the controls, their selection, the same-support status, and the two flags
    written empty here (``store`` fills ``not_blind``; ``judge`` fills ``mixed_guards``)."""
    document["controls"] = list(m.controls)
    if m.control_selection:
        # A J-Lens candidate draws no selection-matched controls (no probe practice rows), so it
        # carries no selection summary; the field is optional in the run contract (batch
        # 2026-12-19).
        document["control_selection"] = dict(m.control_selection)
    document["same_support"] = m.same_support
    if m.rescore is not None:
        document["rescore"] = dict(m.rescore)
    document["not_blind"] = []
    document["mixed_guards"] = []


def invalid_answer(
    result: dict[str, Any], m: Material, settings: WSPSettings, now: dt.datetime, problem: str
) -> Judged:
    """An answer (one call's, or the calls' together) that cannot be judged: ``unmeasured``,
    ``scorer_contract_invalid`` and the problem, as :func:`judge` records its own."""
    document = _base_document(
        "unmeasured",
        ["scorer_contract_invalid", problem],
        request_sha256=m.run.request_sha256,
        control_seed=m.control_seed,
        control_figures=m.control_figures,
        settings=settings,
        call_id=str(result.get("call_id") or ""),
        metrics_agree=False,
        now=now,
    )
    _a2_fields(document, m)
    return Judged(document, answered=True)


def judge(result: dict[str, Any], m: Material, settings: WSPSettings, now: dt.datetime) -> Judged:
    """The verdict of one scorer answer (steps 6 to 8)."""

    def doc(value: str, reasons: list[str], agree: bool) -> dict[str, Any]:
        out = _base_document(
            value,
            reasons,
            request_sha256=m.run.request_sha256,
            control_seed=m.control_seed,
            control_figures=m.control_figures,
            settings=settings,
            call_id=str(result["call_id"]),
            metrics_agree=agree,
            now=now,
        )
        _a2_fields(out, m)
        if result.get("call_ids"):
            out["scorer"]["call_ids"] = list(result["call_ids"])
        return out

    if m.request["kind"] == JLENS_REQUEST_KIND:
        document, candidate_scores = evaluate_jlens.judge(
            result,
            m.request,
            m.bundle.manifest,
            changed_entries=int(m.candidate.changed_entries),
            seed=bootstrap_seed(m.run.request_sha256),
            b=int(settings.wsp_bootstrap_b),
            min_rows=int(settings.wsp_min_rows_per_class),
            min_false_alarm_rows=int(settings.wsp_min_false_alarm_rows),
            doc=doc,
            set_verdict=_set_verdict,
            # Operator 2026-12-23: judged on the layers the PATCH edits, never on what the
            # scorer happened to answer.
            edited_layers=lineage.lens_layers_by_edit(m.bundle.manifest, m.patch)[1],
        )
        # FR-016.61 holds for the J-Lens kinds too (batch 2026-12-19): one helper, both paths.
        apply_out_of_scope(document, m.run.request, m.candidate.tensors, settings)
        return Judged(document, answered=True, candidate_scores=candidate_scores)
    problem = contract_problem(result, m.request)
    if problem is not None:
        document = doc("unmeasured", ["scorer_contract_invalid", problem], False)
        return Judged(document, answered=True)
    disagreement = metrics_disagree(result)
    if disagreement is not None:
        document = doc(
            "unmeasured", ["scorer_metric_disagreement", f"first at {disagreement}"], False
        )
        return Judged(document, answered=True)
    primary = list(m.request["primary_sets"])
    scored = [s for s in result["sets"] if s["role"] != "calibration"]
    sets = [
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
            **_groups(s),
            **_slices(s),
        )
        for s in scored
    ]
    outcome = verdict.decide(
        sets,
        primary,
        changed_entries=int(m.candidate.changed_entries),
        seed=bootstrap_seed(m.run.request_sha256),
        b=int(settings.wsp_bootstrap_b),
        min_per_class=int(settings.wsp_min_rows_per_class),
        min_false_alarm_rows=int(settings.wsp_min_false_alarm_rows),
        tau_ret_pp=float(settings.wsp_tau_ret_pp),
        min_gain_pp=float(m.run.request.get("min_gain_pp") or 0.0),
        twin_gates=bool(settings.wsp_twin_gates),
        guards=m.run.request.get("guards"),
        bundle_kind=m.bundle.bundle_kind,
    )
    value = outcome.value
    if value == "mixed" and not settings.wsp_emit_mixed:
        # D33 before the contract publishes ``mixed``: the stored value is what it was before A2;
        # ``mixed_guards`` carries the reading (rendered ``mixed:<guard>`` by every reader).
        value = "not_significant"
    document = doc(value, outcome.reasons, True)
    document["guarded_comparisons"] = outcome.guarded_comparisons
    document["completeness"] = outcome.completeness
    document["mixed_guards"] = list(outcome.mixed_guards)
    # FR-016.52 to .55 (D34/D35): retention, the sensitivity grid, eta_twin, the guards.
    document["retention"] = outcome.retention
    document["min_gain_pp"] = outcome.min_gain_pp
    document["sensitivity_grid"] = outcome.grid
    document["twin"] = {
        "gating": bool(settings.wsp_twin_gates),
        "eta": dict(outcome.eta_twin),
    }
    document["guards"] = {
        "origin": "frozen" if m.run.request.get("guards") is not None else "pre_registration",
        "evaluated": outcome.guards,
        "unregistered": outcome.unregistered,
    }
    deltas = {p["name"]: p["deltas"] for p in outcome.per_set}
    document["per_set"] = [
        _set_verdict(s, s["name"] in primary, deltas.get(s["name"], []), outcome) for s in scored
    ]
    by_name = {s["name"]: s for s in scored}
    for entry in document["per_set"]:
        entry["resample_unit"] = outcome.resample_units.get(entry["name"], "row")
        broken_down = group_figures(by_name[entry["name"]])
        if broken_down is not None:
            entry["groups"] = broken_down
        if entry["name"] in outcome.eta_twin:
            entry["eta_twin"] = outcome.eta_twin[entry["name"]]
    apply_out_of_scope(document, m.run.request, m.candidate.tensors, settings)
    if is_acquisition(m.run.request, scored, primary):
        # FR-016.65 (WR-66): the parent has nothing to restore on any primary set.
        document["acquisition"] = True
    if lineage.starts_zeroed(m.run.request):
        # E7 (2026-12-12): the second verdict, from the run's FROZEN request (its margin was set
        # before the run), never from the scorer request ``m.request``.
        document["construction"] = construction(outcome, scored, primary, m.run.request)
    return Judged(
        document,
        answered=True,
        candidate_scores=[(s["name"], list(s["scores"]["candidate"])) for s in scored],
    )


def _slices(one: dict[str, Any]) -> dict[str, Any]:
    """FR-016.52: a set's declared slice column and per-row slice labels, when the answer carries
    them (``slices: {column, ids}``, one label per labelled row). Ids of the wrong length are
    ignored (the set is then one component), never trusted."""
    slices = one.get("slices")
    if not isinstance(slices, dict):
        return {}
    column, ids = slices.get("column"), slices.get("ids")
    if not isinstance(column, str) or not column or not isinstance(ids, list):
        return {}
    if len(ids) != len(one.get("labels") or []):
        return {}
    return {"slice_column": column[:64], "slices": np.asarray([str(i)[:64] for i in ids])}


def _groups(one: dict[str, Any]) -> dict[str, Any]:
    """D31: a set's declared group key and per-row group ids, when the answer carries them
    (``groups: {key, ids}``, one id per labelled row; the field the scorer's contract is to gain,
    FTDD §6.7). A key outside :data:`verdict.GROUP_KEYS` or ids of the wrong length is ignored
    (row resample), never trusted."""
    groups = one.get("groups")
    if not isinstance(groups, dict):
        return {}
    key, ids = groups.get("key"), groups.get("ids")
    if key not in verdict.GROUP_KEYS or not isinstance(ids, list):
        return {}
    if len(ids) != len(one.get("labels") or []):
        return {}
    return {"group_key": str(key), "groups": np.asarray([str(i) for i in ids])}


#: The most groups one set's breakdown lists (run contract ``SetGroups.items``).
MAX_GROUP_ITEMS = 256


def group_figures(one: dict[str, Any]) -> dict[str, Any] | None:
    """D31 (2026-12-26): a set's results broken down by its declared prompt group: per group, its
    rows, classes and every answered head's AUROC on just those rows (``None`` when the group
    lacks a class). ``None`` when the answer declares no usable group for the set. Information
    only: the verdict is decided by :func:`verdict.decide` as before."""
    found = _groups(one)
    if not found:
        return None
    ids: np.ndarray = found["groups"]
    labels = np.asarray(one["labels"], dtype=np.int64)
    heads = {label: np.asarray(v, dtype=np.float32) for label, v in one["scores"].items()}
    names = sorted(set(ids.tolist()))
    items = []
    for gid in names[:MAX_GROUP_ITEMS]:
        mask = ids == gid
        y = labels[mask]
        items.append(
            {
                "id": str(gid)[:128],
                "rows": int(mask.sum()),
                "positives": int((y == 1).sum()),
                "negatives": int((y == 0).sum()),
                "auroc": {label: verdict.auroc(v[mask], y) for label, v in heads.items()},
            }
        )
    return {
        "key": found["group_key"],
        "count": len(names),
        "items": items,
        "truncated": len(names) > MAX_GROUP_ITEMS,
    }


#: FR-016.65: a parent AUROC within this of 0.5 on every primary set is at chance.
ACQUISITION_BAND = 0.02


def apply_out_of_scope(
    document: dict[str, Any],
    request: dict[str, Any],
    tensors: dict[str, Any] | None,
    settings: Any,
) -> list[str]:
    """FR-016.61 (WR-61) on a judged document, probe and J-Lens alike: whatever the target says, a
    move outside the frozen scope makes improved (and mixed) unreachable; a regression stays a
    regression and carries the moves. D34: stored ``out_of_scope`` (WSP_EMIT_OUT_OF_SCOPE, default
    on); off, the pre-A2 fallback ``not_significant``, rendered out_of_scope from
    ``out_of_scope_moves``. An ``unmeasured`` document is left as it is. Returns the moves."""
    if document.get("value") == "unmeasured":
        return []
    moves = out_of_scope_moves(request, tensors, document.get("per_set") or [])
    if moves:
        document["out_of_scope_moves"] = moves
        if document["value"] in ("improved", "not_significant", "mixed"):
            emit = bool(settings.wsp_emit_out_of_scope)
            document["value"] = "out_of_scope" if emit else "not_significant"
            document["reasons"] = [*document["reasons"], *(f"out_of_scope:{x}" for x in moves)]
    return moves


def out_of_scope_moves(
    request: dict[str, Any], tensors: dict[str, Any] | None, per_set: list[dict[str, Any]]
) -> list[str]:
    """FR-016.61: what the candidate moved outside the FROZEN request's ``scope``.

    ``tensor:<name>`` for a changed tensor outside ``scope.tensors`` (null: any editable one);
    ``<set>:<metric>`` for a comparison against the parent, in a family outside
    ``scope.metrics``, whose 95% interval excludes 0 (either way). A request frozen before
    revision 8 has no scope and is never checked.
    """
    scope = request.get("scope")
    if not isinstance(scope, dict):
        return []
    moves: list[str] = []
    allowed = scope.get("tensors")
    if allowed is not None:
        for entry in (tensors or {}).get("tensors", []):
            changed = int(entry.get("changed_entries", 0)) != 0 or entry.get("append") is not None
            if changed and entry.get("name") not in allowed:
                moves.append(f"tensor:{entry.get('name')}")
    families = set(scope.get("metrics") or [])
    for s in per_set:
        for delta in s.get("deltas", []):
            if delta.get("against") != "parent" or delta.get("metric") in families:
                continue
            if delta["lower"] > 0 or delta["upper"] < 0:
                moves.append(f"{s['name']}:{delta['metric']}")
    return moves


def is_acquisition(
    request: dict[str, Any], scored: list[dict[str, Any]], primary: list[str]
) -> bool:
    """FR-016.65 (WR-66): a ``repair`` whose parent AUROC on EVERY primary set is within
    ``ACQUISITION_BAND`` of 0.5 has no behaviour to restore; a ``create`` is construction and is
    never labelled. A set with no parent AUROC (one class) is not at chance: not labelled."""
    if request.get("kind") != "repair":
        return False
    found = 0
    for s in scored:
        if s["name"] not in primary:
            continue
        value = (s["metrics"].get("parent") or {}).get("auroc")
        # 1e-12: "within 0.02" is inclusive, and 0.52 - 0.5 is 0.020000000000000018 in float64.
        if value is None or abs(float(value) - 0.5) > ACQUISITION_BAND + 1e-12:
            return False
        found += 1
    return found > 0


def construction(
    outcome: verdict.Outcome,
    scored: list[dict[str, Any]],
    primary: list[str],
    request: dict[str, Any],
) -> dict[str, Any]:
    """E7's second verdict (operator 2026-11-28; 018 FTDD addendum §2.3), for a candidate built
    from zero: ``constructed`` when, on every primary set, its held-out AUROC is at least the best
    practice-only refit's (the highest of :data:`verdict.REFITS` there) minus the request's
    ``construct_margin``; ``not_constructed`` when a set is not, or the patch changes nothing;
    ``unmeasured`` when the verdict is, or the request carries no margin. ``value`` (and so
    ``improved``) is untouched: building can pass without passing for an improvement."""
    margin = request.get("construct_margin")
    out: dict[str, Any] = {
        "value": "unmeasured",
        "margin": None if margin is None else float(margin),
        "against": "best_refit",
        "reasons": [],
        "per_set": [],
    }
    if outcome.value == "unmeasured":
        out["reasons"] = ["verdict_unmeasured"]
        return out
    if outcome.value == "no_change":
        out["value"], out["reasons"] = "not_constructed", ["no_change"]
        return out
    deltas = {p["name"]: p["deltas"] for p in outcome.per_set}
    failing: list[str] = []
    for s in scored:
        if s["name"] not in primary:
            continue
        metrics = s["metrics"]
        candidate = metrics.get("candidate", {}).get("auroc")
        refits = [
            (f"{BASELINE_PREFIX}{k}", metrics[f"{BASELINE_PREFIX}{k}"].get("auroc"))
            for k in verdict.REFITS
            if f"{BASELINE_PREFIX}{k}" in metrics
            and metrics[f"{BASELINE_PREFIX}{k}"].get("auroc") is not None
        ]
        best, refit_auroc = max(refits, key=lambda x: float(x[1])) if refits else (None, None)
        gap = (
            None
            if candidate is None or refit_auroc is None
            else float(candidate) - float(refit_auroc)
        )
        interval = next(
            (
                d
                for d in deltas.get(s["name"], [])
                if d["metric"] == "auroc" and d["against"] == best
            ),
            None,
        )
        within = gap is not None and margin is not None and gap >= -float(margin)
        if not within:
            failing.append(f"{s['name']}:not_within_margin_of_{best or 'a_refit'}")
        out["per_set"].append(
            {
                "name": s["name"],
                "best_refit": best,
                "candidate_auroc": None if candidate is None else float(candidate),
                "refit_auroc": None if refit_auroc is None else float(refit_auroc),
                "gap": gap,
                "lower": None if interval is None else interval["lower"],
                "upper": None if interval is None else interval["upper"],
                "within_margin": within,
            }
        )
    if margin is None:
        out["reasons"] = ["construct_margin_not_set"]
        return out
    judged = {p["name"] for p in out["per_set"]}
    missing = [name for name in primary if name not in judged]
    if missing or not primary:
        # 2026-12-12 review: a primary set with no scores used to pass vacuously ("every primary
        # set" over none of them); the reading is unmeasured instead.
        out["reasons"] = [f"{name}:not_scored" for name in missing] or ["no_primary_set"]
        return out
    out["value"] = "not_constructed" if failing else "constructed"
    out["reasons"] = failing
    return out


#: The scorer's head labels for baselines (``baseline:<kind>``, ``verdict.BASELINES``).
BASELINE_PREFIX = "baseline:"


def _strictly_better(delta: dict[str, Any]) -> bool:
    """A delta whose 95% interval excludes zero on the better side (``verdict.decide``'s
    ``better``): below zero for a metric that is worse when higher (a false-alarm rate), above
    zero for one that is worse when lower (AUROC, recall)."""
    if delta["worse_if"] == "higher":
        return bool(delta["upper"] < 0)
    return bool(delta["lower"] > 0)


def _set_value(name: str, outcome: verdict.Outcome, deltas: list[dict[str, Any]]) -> str:
    """One set's value. A set reads ``improved`` only when it was compared, nothing blocked it
    (review 016-P2, R16P2-2: a ``regressed`` verdict's primary set read ``improved`` though the
    candidate had not beaten the control there, because a regressed outcome's reasons name only
    the regressions), AND a delta against the PARENT is strictly better (2026-11-28, the
    phase-2 round: every candidate's everyday false-alarm set read ``improved`` over deltas of
    exactly 0 with interval [0, 0], because a false-alarm set only guards "no worse" and is never
    blocked for being equal). Beating a baseline while tying the parent is ``not_significant``
    (operator, 2026-11-27 ~22:15 ET, locked). A primary set that nothing blocked has its AUROC
    delta against the parent strictly better already, so the last rule changes only the
    false-alarm sets."""
    if outcome.value in ("unmeasured", "no_change"):
        return outcome.value
    prefix = f"{name}:"
    if outcome.value == "regressed" and any(r.startswith(prefix) for r in outcome.reasons):
        return "regressed"
    own = (prefix, f"retention:{name}/")
    mine = [r for r in outcome.blocked if r.startswith(own) or r == f"retention:{name}"]
    mine += [r for r in outcome.blocked if r.startswith("ancestor:") and r.endswith(f":{name}")]
    if mine or not deltas:
        return "not_significant"
    if not any(d["against"] == "parent" and _strictly_better(d) for d in deltas):
        return "not_significant"
    return "improved"


def _set_verdict(
    one: dict[str, Any], primary: bool, deltas: list[dict[str, Any]], outcome: verdict.Outcome
) -> dict[str, Any]:
    candidate = one["metrics"]["candidate"]
    negatives = int(candidate["negatives"])
    fired = one["excluded"]["truncated_fired"]
    heads = []
    parent_sha = scores_sha256(one["scores"]["parent"]) if "parent" in one["scores"] else None
    for label in sorted(one["scores"]):
        metrics, bar = one["metrics"][label], one["bars"][label]
        false_alarms = metrics["false_alarms_at_bar"]
        sha = scores_sha256(one["scores"][label])
        heads.append(
            {
                "label": label,
                "auroc": metrics["auroc"],
                "recall_at_bar": metrics["recall_at_bar"],
                "false_alarms_at_bar": false_alarms,
                "false_alarm_rate": (
                    None if false_alarms is None or not negatives else false_alarms / negatives
                ),
                "bar": {
                    "threshold": bar["threshold"],
                    "source": bar["source"],
                    "target_fpr": bar["target_fpr"],
                    "realised_fpr": bar["realised_fpr"],
                },
                "fvu": None,
                "l0": None,
                "dead_fraction": None,
                "scores_sha256": sha,
                # 2026-11-28 (operator, 2026-11-27 ~22:10 ET, fix 8): a baseline whose scores are
                # the parent's, byte for byte, on this set. It stays among the baselines
                # ``improved`` must beat (beating it is beating the parent, already required).
                **(
                    {"identical_to_parent": sha == parent_sha}
                    if label.startswith(BASELINE_PREFIX)
                    else {}
                ),
            }
        )
    return {
        "name": one["name"],
        "role": one["role"],
        "primary": primary,
        "rows": int(one["rows"]),
        "positives": int(candidate["positives"]),
        "negatives": negatives,
        "excluded_truncated": int(one["excluded"]["truncated"]),
        # Every head's count, keyed by its label (information only, G5; F-2, 2026-11-19: the
        # schema had one literal key `label`, so only the candidate's count was kept).
        "truncated_fired": {label: int(fired[label]) for label in sorted(fired)},
        "heldout_uses": 1,  # filled in from the stored count when the verdict is stored
        "heads": heads,
        "deltas": deltas,
        "value": _set_value(one["name"], outcome, deltas),
    }


# ----------------------------------------------------------------------------- storing


def stored_verdict(
    session: Session, candidate_id: str, request_sha256: str | None = None
) -> WspVerdict | None:
    """The candidate's verdict under ``request_sha256``; by default its RUN's digest, so the
    verdict ``evaluate`` decided. A re-score (2026-12-26) is stored under its own digest and is
    never returned here unless asked for by that digest."""
    if request_sha256 is None:
        request_sha256 = session.scalar(
            sa.select(WspRun.request_sha256)
            .join(WspCandidate, WspCandidate.run_id == WspRun.run_id)
            .where(WspCandidate.candidate_id == candidate_id)
        )
    return session.scalar(
        sa.select(WspVerdict)
        .where(
            WspVerdict.candidate_id == candidate_id,
            WspVerdict.request_sha256 == request_sha256,
        )
        .order_by(WspVerdict.created_at.desc())
        .limit(1)
    )


def answered(row: WspVerdict) -> bool:
    return bool(((row.document or {}).get("scorer") or {}).get("call_id"))


def _use_keys(manifest: dict[str, Any]) -> list[tuple[str, str, str]]:
    ref = manifest["heldout_ref"]
    return [(ref["owner"], s["name"], s["row_ids_sha256"]) for s in ref["sets"]]


def experiment_of(run: WspRun) -> str:
    """D32: the experiment a run belongs to, for the reuse count: its ``caller_ref`` (the
    caller's experiment id), or ``""`` for a run filed without one (all such runs count as one
    experiment, so a reuse among them is flagged rather than missed)."""
    return run.caller_ref or ""


def _total_uses(session: Session, owner: str, name: str, digest: str) -> int:
    return int(
        session.scalar(
            sa.select(sa.func.coalesce(sa.func.sum(WspHeldoutUse.heldout_uses), 0)).where(
                WspHeldoutUse.owner == owner,
                WspHeldoutUse.set_name == name,
                WspHeldoutUse.row_ids_sha256 == digest,
            )
        )
        or 0
    )


def check_call_cap(session: Session, manifest: dict[str, Any], settings: WSPSettings) -> None:
    """PF-46: past ``WSP_SCORER_MAX_CALLS_PER_HELDOUT`` uses of a held-out set (over every
    experiment), nothing is sent."""
    cap = int(settings.wsp_scorer_max_calls_per_heldout)
    for owner, name, digest in _use_keys(manifest):
        used = _total_uses(session, owner, name, digest)
        if used >= cap:
            raise refuse(
                "wsp_heldout_call_cap_reached",
                f"Held-out set {name!r} has been scored {used} times, the cap "
                f"(WSP_SCORER_MAX_CALLS_PER_HELDOUT = {cap}); nothing was sent. The way forward is "
                "a bundle over new held-out rows.",
                set=name,
                row_ids_sha256=digest,
                heldout_uses=used,
            )


@dataclass(frozen=True)
class Uses:
    #: Per set: the count over every experiment after this use (what ``heldout_uses`` reports).
    total: dict[str, int]
    #: Per set: the count within this run's experiment after this use (D32's reuse test).
    experiment: dict[str, int]


def count_uses(
    session: Session,
    manifest: dict[str, Any],
    candidate_id: str,
    now: dt.datetime,
    experiment: str = "",
) -> Uses:
    """FR-016.29: one more use of every held-out set, INSIDE the verdict's transaction, keyed by
    (owner, set, row-id digest, experiment) since A2 (D32)."""
    total: dict[str, int] = {}
    within: dict[str, int] = {}
    for owner, name, digest in _use_keys(manifest):
        key = (owner, name, digest, experiment)
        row = session.get(WspHeldoutUse, key, with_for_update=True)
        if row is None:
            row = WspHeldoutUse(
                owner=owner,
                set_name=name,
                row_ids_sha256=digest,
                experiment=experiment,
                heldout_uses=0,
                last_used_at=now,
            )
            session.add(row)
        row.heldout_uses += 1
        row.last_used_at = now
        row.last_candidate_id = candidate_id
        session.flush()
        within[name] = row.heldout_uses
        total[name] = _total_uses(session, owner, name, digest)
    return Uses(total, within)


def selected_with_heldout(session: Session, run: WspRun) -> bool:
    """D32's second reason: the run started from a candidate whose held-out verdict was already
    known when the run was filed, so held-out scores took part in choosing what to edit."""
    parent = run.request.get("parent") or {}
    if parent.get("kind") != "candidate":
        return False
    rows = session.scalars(
        sa.select(WspVerdict).where(
            WspVerdict.candidate_id == str(parent.get("ref")),
            WspVerdict.created_at <= run.created_at,
        )
    ).all()
    return any(answered(row) for row in rows)


def not_blind(uses_in_experiment: dict[str, int], selected: bool) -> list[str]:
    """D32: the flag's reasons, a FLAG and never a block: ``heldout_reused:<set>`` for each set
    already scored in this experiment, and ``selected_with_heldout``."""
    out = [f"heldout_reused:{name}" for name, n in uses_in_experiment.items() if n > 1]
    if selected:
        out.append("selected_with_heldout")
    return out


def document_of(
    session: Session,
    run: WspRun,
    *,
    verdict_row: WspVerdict | None = None,
    verdict_document: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The live ``miforge.wsp-run/v1`` document: the candidate, its lineage and its verdict."""
    from wsp.models import WspCandidate as Candidate

    bundle = session.get(WspBundle, run.bundle_sha256)
    candidate = session.scalar(sa.select(Candidate).where(Candidate.run_id == run.run_id))
    row = verdict_row
    if row is None and candidate is not None and verdict_document is None:
        row = stored_verdict(session, candidate.candidate_id)
    return runs.run_document(
        run,
        None if bundle is None else bundle.manifest,
        reruns=runs.program_reruns(session, run.program_sha256),
        candidate=candidate,
        chain=[] if candidate is None else lineage.chain_shas(session, candidate),
        verdict=(
            verdict_document
            if verdict_document is not None
            else (None if row is None else dict(row.document))
        ),
        run_sha256=None if row is None else row.run_sha256,
        regate=_regate(bundle, candidate, run),
        usage=runs.live_usage(session, run),
    )


def _regate(bundle: WspBundle | None, candidate: Any, run: WspRun) -> dict[str, Any] | None:
    """A J-Lens candidate's re-gate list from its stored patch (FR-025.16), else ``None``."""
    if bundle is None or candidate is None or bundle.bundle_kind not in JLENS_KINDS:
        return None
    patch_json, _ = lineage.stored_patch(get_wsp_settings(), candidate)
    return lineage.regate(bundle.manifest, json.loads(patch_json), dict(run.request))


def snapshot_bytes(document: dict[str, Any]) -> bytes:
    """FR-016.33a: RFC 8785 of the document WITHOUT ``run_sha256`` and ``program_reruns``."""
    return jcs_bytes(
        {k: v for k, v in document.items() if k not in ("run_sha256", "program_reruns")}
    )


def scores_dir(settings: WSPSettings, run_id: str, verdict_id: str) -> Path:
    return runs.run_dir(settings, run_id) / "verdicts" / verdict_id


def store(
    session: Session,
    m: Material,
    judged: Judged,
    settings: WSPSettings,
    now: dt.datetime,
    replace: WspVerdict | None,
) -> dict[str, Any]:
    """Step 9, in one savepoint. A duplicate ``(candidate, request_sha256)`` (a concurrent call)
    rolls the whole savepoint back - counts included - and the stored verdict is returned."""
    from wsp.schemas import validate_run

    document = judged.document
    document["verdict_id"] = new_verdict_id()
    try:
        with session.begin_nested():
            if replace is not None:
                session.delete(replace)
                session.flush()
            if judged.answered:
                uses = count_uses(
                    session,
                    m.bundle.manifest,
                    m.candidate.candidate_id,
                    now,
                    experiment_of(m.run),
                )
                for entry in document["per_set"]:
                    entry["heldout_uses"] = uses.total[entry["name"]]
                document["not_blind"] = not_blind(
                    {e["name"]: uses.experiment[e["name"]] for e in document["per_set"]},
                    selected_with_heldout(session, m.run),
                )
            full = document_of(session, _actual(m.run), verdict_document=document)
            raw = snapshot_bytes(full)
            run_sha256 = hashlib.sha256(raw).hexdigest()
            validate_run({**full, "run_sha256": run_sha256})
            session.add(
                WspVerdict(
                    verdict_id=document["verdict_id"],
                    candidate_id=m.candidate.candidate_id,
                    request_sha256=m.run.request_sha256,
                    value=document["value"],
                    document=document,
                    snapshot=raw,
                    run_sha256=run_sha256,
                    scorer_owner=OWNER,
                    created_at=now,
                    # ENH-018 label (IC-5): a verdict without it was computed before 028.
                    math_fix_version=MATH_FIX_VERSION,
                )
            )
            session.flush()
    except IntegrityError:
        existing = stored_verdict(session, m.candidate.candidate_id, m.run.request_sha256)
        if existing is None:  # pragma: no cover - the unique key names this very row
            raise
        return dict(existing.document)
    _write_scores(settings, m.run.run_id, document["verdict_id"], judged.candidate_scores)
    return document


def _write_scores(
    settings: WSPSettings, run_id: str, verdict_id: str, sets: list[tuple[str, list[float]]]
) -> None:
    """The candidate head's per-set scores (FR-016.34), named by their position in ``per_set``."""
    if not sets:
        return
    directory = scores_dir(settings, run_id, verdict_id)
    directory.mkdir(parents=True, exist_ok=True)
    for index, (_name, values) in enumerate(sets):
        (directory / f"{index}.f32").write_bytes(np.asarray(values, dtype="<f4").tobytes())


# ----------------------------------------------------------------------------- the entry point


def evaluate(
    session: Session,
    candidate_id: str,
    request_sha256: Any,
    *,
    settings: WSPSettings | None = None,
    transport: httpx.BaseTransport | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """``POST /wsp/candidates/{id}/evaluate``: the stored (or new) verdict document."""
    settings = settings or get_wsp_settings()
    now = now or utcnow()
    candidate = get_candidate(session, candidate_id)
    run = runs.get_run(session, candidate.run_id)
    if request_sha256 != run.request_sha256:
        raise refuse(
            "wsp_request_sha256_mismatch",
            "request_sha256 is not this candidate's run's; read it from GET /wsp/runs/{run_id}.",
            candidate_id=candidate_id,
        )
    return _evaluate_as(session, candidate, run, settings, transport, now)


def _evaluate_as(
    session: Session,
    candidate: WspCandidate,
    run: Any,
    settings: WSPSettings,
    transport: httpx.BaseTransport | None,
    now: dt.datetime,
    rescore: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Steps 1 to 9 for ``run`` (the candidate's run, or a re-score's view of it)."""
    from clients.miworkbench import ScoreRefused, refusal_of, score, scorer_client

    candidate_id = candidate.candidate_id
    existing = stored_verdict(session, candidate_id, run.request_sha256)
    if existing is not None and answered(existing):
        return dict(existing.document)
    # FR-018.29 (018 18.1): an A2 candidate is scored only once a replay rebuilt it. A re-score
    # records no evaluate request (it would be retried under the run's digest, not its own).
    reproduce.require(session, settings, candidate, None if rescore else run.request_sha256)
    m = material(session, settings, candidate, run)
    if rescore is not None:
        m = dataclasses.replace(m, rescore=rescore)
    if not settings.miworkbench_api_url:
        judged = no_answer("miworkbench_not_configured", m, settings, now)
        return store(session, m, judged, settings, now, existing)
    check_call_cap(session, m.bundle.manifest, settings)
    # A J-Lens request goes out whole and its answer is checked by ``evaluate_jlens.judge`` (025);
    # the probe split (D29) and its per-call contract check apply to every other kind (batch
    # 2026-12-19: A2's loop ran the probe check on a lens answer, which has no ``bars``).
    jlens = m.request["kind"] == JLENS_REQUEST_KIND
    calls = (
        [m.request]
        if jlens
        else split_request(m.request, int(settings.wsp_score_max_heads_per_call))
    )
    answers: list[dict[str, Any]] = []
    try:
        with scorer_client(
            settings.miworkbench_api_url, transport, deadline_s=settings.wsp_scorer_deadline_s
        ) as client:
            for call in calls:
                one = score(client, call)
                problem = None if jlens else contract_problem(one, call)
                if problem is not None:
                    judged = invalid_answer(one, m, settings, now, problem)
                    return store(session, m, judged, settings, now, existing)
                answers.append(one)
    except ScoreRefused as refused:
        if refused.code == "scorer_busy":
            raise refuse(
                "wsp_scorer_busy",
                "miWorkbench's scorer is busy; nothing was stored or counted. Call evaluate "
                "again shortly.",
            ) from refused
        if refused.code == "heldout_set_head_budget_exhausted":
            body = refusal_of(refused.body) or {}
            reason = f"heldout_set_head_budget_exhausted:{body.get('set', '')}"
        elif refused.code in ("scorer_unreachable", "scorer_contract_invalid"):
            reason = refused.code
        else:
            reason = f"scorer_refused:{refused.code}"
        return store(session, m, no_answer(reason, m, settings, now), settings, now, existing)
    merged = answers[0] if jlens else merge_answers(answers)
    if isinstance(merged, str):
        judged = invalid_answer(answers[0], m, settings, now, merged)
        return store(session, m, judged, settings, now, existing)
    return store(session, m, judge(merged, m, settings, now), settings, now, existing)


def get_candidate(session: Session, candidate_id: str) -> WspCandidate:
    row = session.get(WspCandidate, candidate_id)
    if row is None:
        raise refuse(
            "wsp_candidate_not_found",
            f"No WSP candidate with id {candidate_id!r}.",
            candidate_id=candidate_id,
        )
    return row


def run_requested(
    session: Session,
    *,
    settings: WSPSettings | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, str]:
    """Debt 2026-12-23: evaluate every candidate whose evaluate was refused
    ``wsp_candidate_reproduction_pending``, once its replay has settled. The caller's one evaluate
    (approved where its app gates it) thus yields the verdict without a second call.

    A candidate whose replay is still pending is left for the next sweep. One whose replay failed
    or did not rebuild it is dropped (its replay record says why; a new evaluate starts over).
    Answers ``{candidate_id: outcome}``; the request is cleared before evaluating, so a refusal
    is never retried in a loop."""
    from core.errors import Refusal

    settings = settings or get_wsp_settings()
    requests = session.scalars(sa.select(WspEvaluateRequest)).all()
    out: dict[str, str] = {}
    for request in requests:
        candidate = get_candidate(session, request.candidate_id)
        found = reproduce.state(session, settings, candidate)
        if found.state == "pending":
            out[candidate.candidate_id] = "pending"
            continue
        sha = request.request_sha256
        session.delete(request)
        session.commit()
        if found.state not in ("reproduced", "not_required"):
            out[candidate.candidate_id] = f"dropped:{found.state}"
            continue
        try:
            evaluate(session, candidate.candidate_id, sha, settings=settings, transport=transport)
            session.commit()
            out[candidate.candidate_id] = "evaluated"
        except Refusal as refusal:
            session.rollback()
            out[candidate.candidate_id] = f"refused:{refusal.code}"
        except Exception as exc:  # one candidate's failure never stops the sweep
            session.rollback()
            out[candidate.candidate_id] = f"error:{type(exc).__name__}"
    return out


# ----------------------------------------------------------------------------- re-scoring
#
# 2026-12-26 (producer side of control re-scoring): a candidate and its controls (parent, the
# permuted and selection-matched control heads, the baselines) scored AGAIN with new evaluation
# settings, without re-running the editor. The heads are rebuilt from the stored patch exactly as
# ``evaluate`` builds them; only the settings below change. The result is a NEW verdict row keyed
# by the re-score's own digest, so the run's verdict is never replaced and the same settings
# twice return the stored re-score (no call, no count). Each scorer call is a held-out use, like
# any evaluation (FR-016.29), so ``not_blind`` reports it.

RESCORE_KEYS = ("primary_sets", "min_gain_pp", "guards", "B")
MIN_B, MAX_B = 100, 100_000


class _RunView:
    """The run as a re-score reads it: its frozen request with the new settings, under the
    re-score's digest. Every other attribute is the run's own."""

    def __init__(self, run: WspRun, request: dict[str, Any], request_sha256: str) -> None:
        self._run = run
        self.request = request
        self.request_sha256 = request_sha256

    def __getattr__(self, name: str) -> Any:
        return getattr(self._run, name)


def _actual(run: Any) -> WspRun:
    return run._run if isinstance(run, _RunView) else run


def rescore_settings(
    body: Any, manifest: dict[str, Any], run: WspRun, settings: WSPSettings
) -> dict[str, Any]:
    """The re-score's settings, checked and made canonical; refuses ``validation_failed``."""
    from wsp import freeze

    if not isinstance(body, dict) or set(body) - set(RESCORE_KEYS) or not body:
        raise refuse(
            "validation_failed",
            "The body names at least one evaluation setting to change: "
            + ", ".join(RESCORE_KEYS)
            + ". A key left out keeps the run's value.",
            accepted=list(RESCORE_KEYS),
        )
    out: dict[str, Any] = {}
    if "primary_sets" in body:
        primary = body["primary_sets"]
        scored = {
            s["name"] for s in manifest["heldout_ref"]["sets"] if s.get("role") != "calibration"
        }
        if (
            not isinstance(primary, list)
            or not primary
            or len(set(primary)) != len(primary)
            or any(p not in scored for p in primary)
        ):
            raise refuse(
                "validation_failed",
                "primary_sets is a non-empty list of the bundle's scored held-out sets: "
                + ", ".join(sorted(scored)),
            )
        out["primary_sets"] = [str(p) for p in primary]
    if "min_gain_pp" in body:
        out["min_gain_pp"] = freeze.min_gain_in_effect({"min_gain_pp": body["min_gain_pp"]})
        if out["min_gain_pp"] is None:
            raise refuse("validation_failed", "min_gain_pp is a number of percentage points.")
    if "guards" in body:
        primary = out.get("primary_sets") or list(run.request.get("primary_sets") or [])
        out["guards"] = freeze.guards_in_effect(
            {"guards": body["guards"]}, manifest, primary, float(settings.wsp_tau_ret_pp)
        )
    if "B" in body:
        b = body["B"]
        if isinstance(b, bool) or not isinstance(b, int) or not MIN_B <= b <= MAX_B:
            raise refuse("validation_failed", f"B is an integer from {MIN_B} to {MAX_B}.")
        out["B"] = b
    return out


def rescore_digest(run_request_sha256: str, changed: dict[str, Any]) -> str:
    """The re-score's request digest: RFC 8785 of ``{of_request_sha256, settings}``."""
    return jcs_sha256({"of_request_sha256": run_request_sha256, "settings": changed})


def rescore(
    session: Session,
    candidate_id: str,
    body: Any,
    *,
    settings: WSPSettings | None = None,
    transport: httpx.BaseTransport | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """``POST /wsp/candidates/{id}/rescore``: the candidate and its controls scored with new
    evaluation settings; answers the new verdict document (``rescore`` names what changed)."""
    settings = settings or get_wsp_settings()
    candidate = get_candidate(session, candidate_id)
    run = runs.get_run(session, candidate.run_id)
    bundle = session.get(WspBundle, run.bundle_sha256)
    if bundle is None or bundle.import_status != "imported":
        raise refuse("wsp_bundle_not_found", "The candidate's bundle is not stored.")
    if bundle.bundle_kind in JLENS_KINDS:
        raise refuse(
            "validation_failed",
            "A J-Lens candidate's verdict is decided on its fidelity checks, which have no "
            "primary sets, gain floor or guards to change; it is not re-scored.",
            candidate_id=candidate_id,
        )
    changed = rescore_settings(body, bundle.manifest, run, settings)
    digest = rescore_digest(run.request_sha256, changed)
    request = dict(run.request)
    for key in ("primary_sets", "min_gain_pp", "guards"):
        if key in changed:
            request[key] = changed[key]
    view = _RunView(run, request, digest)
    effective = (
        settings.model_copy(update={"wsp_bootstrap_b": changed["B"]})
        if "B" in changed
        else settings
    )
    return _evaluate_as(
        session,
        candidate,
        view,
        effective,
        transport,
        now or utcnow(),
        rescore={"of_request_sha256": run.request_sha256, "settings": changed},
    )


def list_rescores(session: Session, candidate_id: str) -> list[dict[str, Any]]:
    """The candidate's re-scores, newest first: each verdict document as stored."""
    candidate = get_candidate(session, candidate_id)
    run = runs.get_run(session, candidate.run_id)
    rows = session.scalars(
        sa.select(WspVerdict)
        .where(
            WspVerdict.candidate_id == candidate_id,
            WspVerdict.request_sha256 != run.request_sha256,
        )
        .order_by(WspVerdict.created_at.desc(), WspVerdict.verdict_id.desc())
    ).all()
    return [dict(row.document) for row in rows]
