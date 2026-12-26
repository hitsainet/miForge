"""``fold_not_proven`` (feature 026, FR-026.14, PD-026-5): a fold is handed on only once proven.

A checkpoint whose manifest carries a fold's ``applied_patch`` may be a run's base (a continue, a
branch, a ``resume_from``) only when its equivalence report says ``proven``. The report file
(``fold_report.json`` in the fold's run directory, :mod:`services.folds.equivalence`) is the
authority, as the manifest is for everything else (ADR-004, PD-026-7): no database row is read,
so the guard holds in a task with no session and after a lost index. A folded **control** is never
handed on, whatever its report says.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.errors import refuse

CODE = "fold_not_proven"
FOLD_PROVIDER = "miforge-fold"


def equivalence_of(doc: Mapping[str, Any], directory: Path) -> str | None:
    """``None`` for a checkpoint that is not a fold's; else ``control``, ``proven``, ``failed`` or
    ``unproven`` (no report yet)."""
    patch = doc.get("applied_patch")
    if not isinstance(patch, Mapping) or patch.get("provider") != FOLD_PROVIDER:
        return None
    if patch.get("role") != "fold":
        return "control"
    from services.folds.equivalence import REPORT_NAME

    # ``directory`` is the step directory; the report sits in its run directory.
    path = Path(directory).parent / REPORT_NAME
    if not path.is_file():
        return "unproven"
    verdict = json.loads(path.read_text("utf-8")).get("verdict")
    return "proven" if verdict == "proven" else "failed"


def equivalence_of_fold(fold_id: str | None, *, root: Path | None = None) -> str | None:
    """The mark a checkpoint written by fold ``fold_id`` carries on the checkpoint and tree
    screens (FR-026.14): ``None`` for no fold, else ``control``, ``proven``, ``failed`` or
    ``unproven``. The same files :func:`equivalence_of` reads, found from the fold's run
    directory: its ``fold.json`` says the role, its report the verdict. A fold whose record file
    is missing reads ``unproven``: nothing on disk proves it."""
    if not isinstance(fold_id, str):
        return None
    from services.checkpoints.paths import run_dir
    from services.fold_record import RECORD_NAME

    try:
        directory = run_dir(fold_id, root=root)
    except Exception:
        return "unproven"
    record = directory / RECORD_NAME
    role = json.loads(record.read_text("utf-8")).get("role") if record.is_file() else "fold"
    doc = {"applied_patch": {"provider": FOLD_PROVIDER, "role": role}}
    # ``equivalence_of`` takes the step directory and reads its parent.
    return equivalence_of(doc, directory / "step")


def require_proven(doc: Mapping[str, Any], directory: Path, *, use: str) -> None:
    """Refuse :data:`CODE` unless ``doc`` is not a fold's, or is a proven fold."""
    state = equivalence_of(doc, directory)
    if state is None or state == "proven":
        return
    reason = (
        "is a folded control, which is never handed on"
        if state == "control"
        else f"is {state}: its equivalence session has not proven it"
    )
    raise refuse(
        CODE,
        f"Checkpoint {doc.get('name')!r} {reason}; it cannot be used as {use}. Walk the fold's "
        "equivalence session (POST /folds/{fold_id}/phases/{phase}) until it is proven.",
        checkpoint=doc.get("name"),
        equivalence=state,
        use=use,
    )
