"""FR-016.55 (WR-46, D34): a stacked patch's guards include every metric an ancestor's verdict
recorded as improved, written into the frozen request at freeze with ``from: <candidate_id>``.

Chaining is refused at freeze today (``wsp_phase_not_enabled``, review 016-P2, R16P2-3), so the
caller reads these only for a start whose parent is a candidate; the union itself is
``freeze.guards_in_effect`` and is the same whichever caller passes the ancestors.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session


def improved_metrics(candidate_id: str, document: dict[str, Any]) -> list[dict[str, Any]]:
    """The guards one ancestor verdict contributes: per set whose own value is ``improved``, each
    metric whose comparison against the parent is strictly better (its interval excludes 0)."""
    out: list[dict[str, Any]] = []
    for entry in document.get("per_set") or []:
        if entry.get("value") != "improved":
            continue
        for delta in entry.get("deltas") or []:
            if delta.get("against") != "parent":
                continue
            better = delta["lower"] > 0 if delta.get("worse_if") == "lower" else delta["upper"] < 0
            if better:
                out.append(
                    {
                        "metric": str(delta["metric"]),
                        "set": str(entry["name"]),
                        "tolerance": 0.0,
                        "from": candidate_id,
                    }
                )
    return out


def ancestor_guards(session: Session, body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every ancestor's improved metrics for a start body whose parent is a candidate (nearest
    first); ``[]`` for any other start."""
    from wsp import evaluate, lineage
    from wsp.models import WspCandidate

    parent = body.get("parent") or {}
    if parent.get("kind") != "candidate":
        return []
    candidate = session.get(WspCandidate, str(parent.get("ref")))
    if candidate is None:
        return []
    out: list[dict[str, Any]] = []
    for step in lineage.walk(session, candidate):
        row = evaluate.stored_verdict(session, step.candidate_id)
        if row is not None:
            out += improved_metrics(step.candidate_id, dict(row.document))
    return out
