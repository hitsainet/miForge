"""Re-verdicts: a run's stored verdict concluded again under today's decision rules (016 FTASKS
30.8; operator decision 2026-12-20).

A re-verdict reads ONLY stored evidence: the run's verdict document (``per_set[].deltas``, its
heads, retention components and eta_twin) and the run's frozen request (guards, ``min_gain_pp``,
scope). :func:`wsp.verdict.reconclude` applies the same reading and conclusion code as
``verdict.decide``; nothing is resampled and no scorer is called. What that cannot re-apply (the
K selection-matched controls, the same-support control, the grouped resample) is named in the
document's ``not_reevaluated``, so a reader never takes a re-verdict for a fresh measurement.

Records are append-only (``mf_wsp_reverdicts``): a re-verdict never changes the stored verdict,
and each one names the verdict it re-read (``verdict_id``) and the record it supersedes
(``supersedes``: the latest earlier re-verdict, else the verdict). ``POST
/wsp/runs/{run_id}/reverdicts`` is gated for agents (``wsp_reverdict``) only when the new value
differs from the latest recorded one (:func:`moves`); ``GET .../reverdict`` previews it.
"""

from __future__ import annotations

import datetime as dt
import json
import secrets
from typing import Any

import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import refuse
from core.thresholds import MATH_FIX_VERSION
from wsp import evaluate, lineage, runs, verdict
from wsp.models import (
    JLENS_KINDS,
    KIND_SPECS,
    WspBundle,
    WspCandidate,
    WspReverdict,
    WspRun,
    WspVerdict,
)
from wsp.settings import WSPSettings, get_wsp_settings

#: The stored values a re-verdict reads again; others were decided before any reading.
RECONCLUDED = ("improved", "not_significant", "regressed", "mixed", "out_of_scope")


def new_reverdict_id() -> str:
    return f"wspr_{secrets.token_hex(6)}"


def _evidence(session: Session, run_id: str) -> tuple[WspRun, WspCandidate, WspVerdict]:
    run = runs.get_run(session, run_id)
    candidate = session.scalar(sa.select(WspCandidate).where(WspCandidate.run_id == run_id))
    row = None if candidate is None else evaluate.stored_verdict(session, candidate.candidate_id)
    if candidate is None or row is None or not evaluate.answered(row):
        raise refuse(
            "wsp_reverdict_no_verdict",
            "This run has no answered verdict to re-read: evaluate its candidate first "
            "(forge_evaluate_now), then re-issue the verdict.",
            run_id=run_id,
        )
    bundle = session.get(WspBundle, run.bundle_sha256)
    # Operator 2026-12-23: a ``jlens_layers`` verdict stores every head's checks per layer in its
    # ``fidelity`` block, so it is re-read from them (:func:`_fidelity`). A watchlist verdict
    # stores no per-row scores to re-read.
    if (
        bundle is not None
        and bundle.bundle_kind in JLENS_KINDS
        and (bundle.bundle_kind != "jlens_layers" or not (row.document or {}).get("fidelity"))
    ):
        raise refuse(
            "wsp_reverdict_unsupported",
            "This J-Lens verdict stores no gate checks to re-read; re-evaluate the candidate "
            "instead.",
            run_id=run_id,
            bundle_kind=bundle.bundle_kind,
        )
    # 034-B (FTASKS 13.6): a barrier verdict is re-read only from its ``barrier`` block (the
    # stored lost-row counts the floor needs). Without it the classifier rules would read the
    # deltas and could lift a verdict the floor regressed.
    if (
        bundle is not None
        and KIND_SPECS[bundle.bundle_kind].verdict_family == "barrier"
        and row.value in RECONCLUDED
        and not (row.document or {}).get("barrier")
    ):
        raise refuse(
            "wsp_reverdict_unsupported",
            "This barrier verdict stores no barrier block (its lost-row counts) to re-read; "
            "re-evaluate the candidate instead.",
            run_id=run_id,
            bundle_kind=bundle.bundle_kind,
        )
    return run, candidate, row


#: Row-count reasons a fidelity re-verdict cannot re-check (no per-row values are stored): a
#: stored verdict that recorded one keeps it.
_ROW_REASONS = ("heads_disagree_on_rows:", "heldout_set_too_small:")


def _fidelity(
    session: Session,
    settings: WSPSettings,
    run: WspRun,
    candidate: WspCandidate,
    stored: dict[str, Any],
) -> verdict.Reconcluded:
    """A ``jlens_layers`` verdict concluded again from its stored per-head checks, judged on the
    layers the candidate's stored patch edits (never on what the scorer answered)."""
    bundle = session.get(WspBundle, run.bundle_sha256)
    assert bundle is not None
    patch_json, _ = lineage.stored_patch(settings, candidate)
    _, edited = lineage.lens_layers_by_edit(bundle.manifest, json.loads(patch_json))
    block = stored["fidelity"]
    sets = [
        verdict.FidelitySet(
            one["name"],
            one["role"],
            {
                label: verdict.FidelityHead(
                    label,
                    np.zeros(0),
                    np.zeros(0),
                    {int(layer): dict(row) for layer, row in by_layer.items()},
                )
                for label, by_layer in one["checks"].items()
            },
        )
        for one in block.get("per_set") or []
    ]
    request = dict(run.request or {})
    layers = [int(x) for x in (bundle.manifest.get("identity") or {}).get("layers") or []]
    primary = [str(x) for x in request.get("primary_sets") or []]
    if not primary:
        raise refuse(
            "wsp_reverdict_unsupported",
            "The run's request names no primary sets, so its J-Lens verdict cannot be re-read.",
            run_id=run.run_id,
        )
    outcome = verdict.decide_fidelity(
        sets,
        primary,
        changed_entries=int(candidate.changed_entries),
        seed=0,
        layers=layers,
        edited_layers=edited,
        diagnostics=False,
    )
    carried = [r for r in stored.get("reasons") or [] if r.startswith(_ROW_REASONS)]
    value, reasons = outcome.value, list(outcome.reasons)
    if carried and value != "no_change":
        value, reasons = "unmeasured", carried + reasons
    not_reevaluated = [
        {
            "rule": "fidelity_diagnostics",
            "why": "KL to the model and top-1 agreement are diagnostics only and keep no per-row "
            "values in the verdict; they never move the value",
        },
        {
            "rule": "row_counts",
            "why": "the held-out row counts are not stored per head; a row-count reason the "
            "stored verdict recorded is carried",
        },
    ]
    return verdict.Reconcluded(value, reasons, [], [], [], {}, not_reevaluated)


def _latest(session: Session, verdict_id: str) -> WspReverdict | None:
    return session.scalar(
        sa.select(WspReverdict)
        .where(WspReverdict.verdict_id == verdict_id)
        .order_by(WspReverdict.created_at.desc(), WspReverdict.reverdict_id.desc())
        .limit(1)
    )


def compute(session: Session, run_id: str, settings: WSPSettings | None = None) -> dict[str, Any]:
    """The re-verdict document for ``run_id``, not stored (``recorded: false``)."""
    settings = settings or get_wsp_settings()
    run, candidate, row = _evidence(session, run_id)
    stored = dict(row.document)
    previous = _latest(session, row.verdict_id)
    previous_value = row.value if previous is None else previous.value
    request = dict(run.request or {})
    fidelity = "fidelity" in stored
    out = (
        _fidelity(session, settings, run, candidate, stored)
        if fidelity
        else verdict.reconclude(
            stored,
            request,
            tau_ret_pp=float(settings.wsp_tau_ret_pp),
            twin_gates=bool(settings.wsp_twin_gates),
        )
    )
    value = out.value
    if value == "mixed" and not settings.wsp_emit_mixed:
        value = "not_significant"
    document: dict[str, Any] = {
        "reverdict_id": None,
        "recorded": False,
        "run_id": run.run_id,
        "candidate_id": candidate.candidate_id,
        "verdict_id": row.verdict_id,
        "supersedes": row.verdict_id if previous is None else previous.reverdict_id,
        "original_value": row.value,
        "previous_value": previous_value,
        "value": value,
        "moved": value != previous_value,
        "reasons": [r[:500] for r in out.reasons],
        "mixed_guards": list(out.mixed_guards),
        "unregistered": list(out.unregistered),
        "guards": list(out.guards),
        "retention": out.retention,
        "rules": {
            "rules_version": MATH_FIX_VERSION,
            "tau_ret_pp": float(settings.wsp_tau_ret_pp),
            "twin_gates": bool(settings.wsp_twin_gates),
            "emit_mixed": bool(settings.wsp_emit_mixed),
            "emit_out_of_scope": bool(settings.wsp_emit_out_of_scope),
            "min_gain_pp": float(request.get("min_gain_pp") or 0.0),
            **({"fidelity_rules": verdict.FIDELITY_RULES} if fidelity else {}),
        },
        "evidence": {
            "source": "stored_verdict",
            "verdict_id": row.verdict_id,
            "run_sha256": row.run_sha256,
            "verdict_rules_version": stored.get("rules_version"),
            "evaluated_at": stored.get("evaluated_at"),
        },
        "not_reevaluated": list(out.not_reevaluated),
        "requested_by": None,
        "approved_as": None,
        "created_at": None,
    }
    if row.value in RECONCLUDED or (fidelity and value in RECONCLUDED):
        # FR-016.61 by the same helper as the live verdict: per_set and the frozen scope.
        scoped = {"value": value, "reasons": document["reasons"], "per_set": stored["per_set"]}
        evaluate.apply_out_of_scope(scoped, request, candidate.tensors, settings)
        document["value"], document["reasons"] = scoped["value"], scoped["reasons"]
        if scoped.get("out_of_scope_moves"):
            document["out_of_scope_moves"] = scoped["out_of_scope_moves"]
        document["moved"] = document["value"] != previous_value
    return document


def moves(session: Session, run_id: str) -> bool:
    """Whether recording ``run_id``'s re-verdict now would change its recorded value."""
    return bool(compute(session, run_id)["moved"])


def record(
    session: Session,
    run_id: str,
    *,
    requested_by: str,
    approval_id: str | None = None,
    now: dt.datetime | None = None,
    settings: WSPSettings | None = None,
) -> dict[str, Any]:
    """Compute and store a re-verdict (append-only); returns its document (``recorded: true``)."""
    now = now or evaluate.utcnow()
    document = compute(session, run_id, settings)
    document.update(
        reverdict_id=new_reverdict_id(),
        recorded=True,
        requested_by=requested_by[:64],
        approved_as=approval_id,
        created_at=runs._iso(now),
    )
    session.add(
        WspReverdict(
            reverdict_id=document["reverdict_id"],
            verdict_id=document["verdict_id"],
            supersedes=document["supersedes"],
            run_id=document["run_id"],
            value=document["value"],
            previous_value=document["previous_value"],
            document=document,
            requested_by=document["requested_by"],
            approval_id=approval_id,
            created_at=now,
        )
    )
    session.flush()
    return document


def list_for_run(session: Session, run_id: str) -> list[dict[str, Any]]:
    """Every recorded re-verdict of ``run_id``, newest first."""
    runs.get_run(session, run_id)
    rows = session.scalars(
        sa.select(WspReverdict)
        .where(WspReverdict.run_id == run_id)
        .order_by(WspReverdict.created_at.desc(), WspReverdict.reverdict_id.desc())
    )
    return [dict(r.document) for r in rows]
