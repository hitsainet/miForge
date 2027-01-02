"""Writing ``mf_folds`` - the record of a fold (feature 026, FR-026.7, FR-026.8; FTDD Q-T2).

**The manifest is authoritative** (ADR-004): a written fold's ``applied_patch`` and the
``fold.json`` record file beside its checkpoint (in the fold's run directory, outside the step
directory whose file set is fixed) say everything its row says, so :func:`rebuild` restores a lost
row from them. A refused or interrupted fold wrote no checkpoint; its row is the only record.

A refusal raised by the plan, before the gate was read as GO, writes no row: the table admits only
``gate_decision = 'go'`` (``gate_is_go``), and a request the plan refused never started, as a
merge's preflight refusal writes none either.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import sqlalchemy as sa

from training.runtypes.tables import FOLDS
from workers.run_record import utcnow

log = logging.getLogger(__name__)

#: The record file's name, in the fold's run directory (not the step directory).
RECORD_NAME = "fold.json"


@dataclass(frozen=True)
class FoldRow:
    id: str
    base_checkpoint_name: str
    base_weights_sha256: str
    intervention_record_id: str
    profile_id: str
    profile_sha256: str
    lens_sha256: str
    gate_decision: str
    gate_record_digest: str
    primitive: str
    layer_scope: dict[str, Any]
    role: str
    outcome: str
    checkpoint_name: str | None = None
    patch_digest: str | None = None
    control_of: str | None = None
    refusal_code: str | None = None
    equivalence: str = "unproven"
    report_sha256: str | None = None
    #: D-026-P1: set for a pack fold (the pack version its base was resolved through).
    pack_id: str | None = None


def record(session: Any, row: FoldRow) -> None:
    """Insert one ``mf_folds`` row. The table's CHECKs are not caught: a row breaking one is a
    claim about a fold nothing can explain."""
    session.execute(sa.insert(FOLDS).values(**asdict(row), created_at=utcnow()))
    log.info(
        "fold recorded",
        extra={
            "code": "fold_recorded",
            "fold_id": row.id,
            "role": row.role,
            "outcome": row.outcome,
            "refusal_code": row.refusal_code,
            "checkpoint": row.checkpoint_name,
        },
    )


def write_record_file(run_directory: Path, row: FoldRow) -> Path:
    """``fold.json``: the row's fields, so the index can be rebuilt from disk (Q-T2)."""
    from core.canonical import write_canonical

    run_directory.mkdir(parents=True, exist_ok=True)
    path = run_directory / RECORD_NAME
    write_canonical(path, asdict(row))
    return path


def row_from_disk(manifest: Mapping[str, Any], run_directory: Path) -> FoldRow | None:
    """The row a written fold's manifest and record file imply, or ``None`` if not a fold's.

    The manifest wins over the record file wherever both say a thing (ADR-004)."""
    patch = manifest.get("applied_patch")
    if not isinstance(patch, Mapping) or patch.get("provider") != "miforge-fold":
        return None
    path = run_directory / RECORD_NAME
    if not path.is_file():
        return None
    saved = json.loads(path.read_text("utf-8"))
    # 026 4.3: the equivalence report beside it (PD-026-7: the report file is authoritative).
    report = run_directory / "fold_report.json"
    if report.is_file():
        from core.canonical import canonical_bytes

        verdict = json.loads(report.read_text("utf-8"))
        saved["equivalence"] = "proven" if verdict.get("verdict") == "proven" else "failed"
        saved["report_sha256"] = hashlib.sha256(canonical_bytes(verdict)).hexdigest()
    intervention = patch.get("intervention") or {}
    gate = intervention.get("gate") or {}
    return FoldRow(
        **{
            **saved,
            "id": str(manifest["run_id"]),
            "checkpoint_name": str(manifest["name"]),
            "base_checkpoint_name": str(manifest["parent"]),
            "outcome": "written",
            "refusal_code": None,
            "role": str(patch.get("role")),
            "patch_digest": patch.get("patch_sha256"),
            "lens_sha256": intervention.get("lens_sha256"),
            "gate_decision": gate.get("decision"),
            "gate_record_digest": gate.get("record_digest"),
            "primitive": intervention.get("primitive"),
            "layer_scope": dict(intervention.get("layer_scope") or {}),
            "intervention_record_id": intervention.get("intervention_record_id"),
            "profile_id": intervention.get("profile_id"),
            "profile_sha256": intervention.get("profile_sha256"),
        }
    )


def rebuild(session: Any, root: Path) -> int:
    """Insert the row of every written fold on disk that has none. Returns the count.

    Rows already present are kept (an equivalence verdict lives only in the row and its report);
    refused and interrupted rows have no artifact and are never touched."""
    from core.atomic_dir import is_temp_dir
    from services.checkpoints import manifest as manifest_module

    records = sorted(Path(root).rglob(RECORD_NAME)) if Path(root).is_dir() else []
    if not records:
        # No fold on disk: nothing to rebuild, and the table is not read at all.
        return 0
    present = set(session.execute(sa.select(FOLDS.c.id)).scalars())
    added = 0
    for path in records:
        run_directory = path.parent
        for manifest_path in sorted(run_directory.rglob(manifest_module.MANIFEST_NAME)):
            if any(is_temp_dir(p) for p in manifest_path.relative_to(root).parts):
                continue
            doc = manifest_module.read(manifest_path.parent)
            row = row_from_disk(doc, run_directory)
            if row is None or row.id in present:
                continue
            record(session, row)
            present.add(row.id)
            added += 1
    return added


__all__ = ["RECORD_NAME", "FoldRow", "rebuild", "record", "row_from_disk", "write_record_file"]
