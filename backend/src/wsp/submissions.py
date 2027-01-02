"""016 FR-016.56 (WR-47, D34; FTASKS 31.5): the run's result is the controller-kept best
admissible candidate, not the editor's last word.

The engine keeps every candidate the editor submits or checkpoints (FR-018.27): ``submissions/
index.json`` and ``submissions/<order>/candidate.json`` (with ``patch/patch.json`` and
``patch/edit.npz`` when it changes weights). Nothing the worker says about them is trusted: each
patch is re-applied to the STORED parent here (``runs.verify_result_patch``: base hashes, the
frozen parent, editable tensors, the run's change limits) and measured on practice validation
(``runs.qualify``, FR-016.30).

**Admissible:** the patch verifies, is within the change limits, changes at least one entry, and
passes FR-016.30's qualification (practice-validation AUROC not below the parent's).
**Kept:** among admissible candidates, the largest practice-validation gain over the parent, then
the smaller update norm, then the earlier order. Held-out data is never read here: the choice is
practice-only, so it never sets ``selected_with_heldout`` (FR-016.29).
**Abstained:** a session whose candidates include at least one ``submit`` and none admissible.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from core.errors import Refusal
from wsp.models import WspRun, WspSubmission
from wsp.settings import WSPSettings

INDEX = "submissions/index.json"
MAX_CANDIDATES = 32


@dataclass
class Row:
    order: int
    kind: str
    label: str | None
    changed_entries: int
    editor_pick: bool
    patch_sha256: str | None = None
    content_sha256: str | None = None
    practice_gain: float | None = None
    update_norm: float | None = None
    admissible: bool = False
    reason: str | None = None
    kept: bool = False
    verified: Any = None
    members: dict[str, bytes] = field(default_factory=dict)


@dataclass
class Choice:
    rows: list[Row]
    kept: Row | None
    editor_pick: int | None

    @property
    def abstained(self) -> bool:
        return self.kept is None and any(r.kind == "submit" for r in self.rows)


def _index(members: dict[str, bytes]) -> dict[str, Any] | None:
    raw = members.get(INDEX)
    if raw is None:
        return None
    try:
        index = json.loads(raw)
    except ValueError:
        return None
    return index if isinstance(index, dict) else None


def _norm(verified: Any) -> float:
    squares = 0.0
    for name, after in verified.edited.items():
        before = verified.base.get(name)
        if before is None:
            continue
        delta = after.values64() - before.values64()
        squares += float((delta * delta).sum())
    return math.sqrt(squares)


def choose(rows: list[Row]) -> Row | None:
    """The kept candidate: largest practice gain, then smaller update norm, then earlier order."""
    admissible = [r for r in rows if r.admissible]
    if not admissible:
        return None
    return min(
        admissible,
        key=lambda r: (-(r.practice_gain or 0.0), r.update_norm or 0.0, r.order),
    )


def assess(
    session: Session, run: WspRun, members: dict[str, bytes], settings: WSPSettings
) -> Choice | None:
    """Verify and measure every kept candidate of an A2 session and choose the result; ``None``
    for a run whose result carries no ``submissions/index.json`` (every run before A2)."""
    from wsp import runs
    from wsp.lineage import starts_zeroed, zeroed

    index = _index(members)
    if index is None:
        return None
    pick = index.get("editor_pick")
    pick = pick if isinstance(pick, int) and not isinstance(pick, bool) else None
    rows: list[Row] = []
    seen: set[int] = set()
    for item in list(index.get("candidates") or [])[:MAX_CANDIDATES]:
        if not isinstance(item, dict):
            continue
        order = item.get("order")
        if isinstance(order, bool) or not isinstance(order, int) or not 1 <= order <= 99:
            continue
        if order in seen:
            # One row per order (the table's key): a repeated listing would fail the intake.
            continue
        seen.add(order)
        kind = str(item["kind"]) if item.get("kind") in ("submit", "checkpoint") else "submit"
        label = item.get("label") if isinstance(item.get("label"), str) else None
        row = Row(
            order=order,
            kind=kind,
            label=None if label is None else label[:64],
            changed_entries=0,
            editor_pick=order == pick,
        )
        rows.append(row)
        prefix = f"submissions/{order}/patch/"
        patch = {
            "patch/patch.json": members.get(prefix + "patch.json"),
            "patch/edit.npz": members.get(prefix + "edit.npz"),
        }
        if patch["patch/patch.json"] is None or patch["patch/edit.npz"] is None:
            row.reason = "no_change: the candidate carries no patch"
            continue
        row.members = {k: v for k, v in patch.items() if v is not None}
        try:
            verified = runs.verify_result_patch(session, run, row.members, settings)
        except Refusal as refusal:
            row.reason = f"{refusal.code}: {refusal.message}"[:300]
            continue
        except Exception as exc:  # a damaged archive member: not admissible, never trusted
            row.reason = f"wsp_patch_malformed: {type(exc).__name__}"[:300]
            continue
        row.verified = verified
        row.patch_sha256 = str(verified.manifest["patch_sha256"])
        row.content_sha256 = str(verified.manifest["content_sha256"])
        row.changed_entries = int(verified.manifest["changed_entries_total"])
        row.update_norm = _norm(verified)
        why = runs.qualify(run, verified, settings)
        parent = verified.base
        if starts_zeroed(run.request):
            parent = zeroed(verified.bundle.manifest, verified.base)
        before = runs.practice_auroc(verified.bundle, parent, settings)
        after = runs.practice_auroc(verified.bundle, verified.edited, settings)
        if before is not None and after is not None:
            row.practice_gain = float(after - before)
        if why is not None:
            row.reason = why[:300]
            continue
        row.admissible = True
    kept = choose(rows)
    if kept is not None:
        kept.kept = True
    if not rows:
        # An index listing no candidate (e.g. a cost cap reached before any submit, with the
        # session's last weights as the top-level patch): the result is chosen as before A2.
        return None
    return Choice(rows, kept, pick)


def summary(choice: Choice) -> list[dict[str, Any]]:
    """The rows as the run's ``a2.submissions`` (the record read and ``forge_wsp_get_run``)."""
    return [
        {
            "order": r.order,
            "kind": r.kind,
            "label": r.label,
            "patch_sha256": r.patch_sha256,
            "changed_entries": r.changed_entries,
            "practice_gain": r.practice_gain,
            "update_norm": r.update_norm,
            "admissible": r.admissible,
            "reason": r.reason,
            "editor_pick": r.editor_pick,
            "kept": r.kept,
        }
        for r in choice.rows
    ]


def store(session: Session, run_id: str, choice: Choice, now: dt.datetime) -> None:
    """One ``mf_wsp_submissions`` row per candidate (written once, at intake)."""
    for r in choice.rows:
        session.add(
            WspSubmission(
                run_id=run_id,
                candidate_order=r.order,
                kind=r.kind,
                label=r.label,
                patch_sha256=r.patch_sha256,
                content_sha256=r.content_sha256,
                changed_entries=r.changed_entries,
                practice_gain=r.practice_gain,
                update_norm=r.update_norm,
                admissible=r.admissible,
                reason=r.reason,
                editor_pick=r.editor_pick,
                kept=r.kept,
                created_at=now,
            )
        )
