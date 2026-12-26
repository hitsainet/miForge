"""``miforge.fold.write`` - write a gated J-Lens intervention into the weights (feature 026,
FTASKS 3.3; FTDD Q-T1 (a): on the processor queue, no card, no GPU approval).

One task writes the fold AND its control (FR-026.8): two new checkpoints, two ``mf_folds`` rows,
the control's ``control_of`` naming the fold. Steps, in order:

1. **Read everything again** (IC-1: the gate may have changed since the approval): the recorded
   gate, the intervention record, the lens document, the served profile, the base's identity; run
   :func:`training.runtypes.fold.plan`. Any refusal raises; no row (the plan refused, nothing
   began).
2. **Fetch the lens and verify it** (D-026-F2): :func:`training.runtypes.fold_lens.fetch_lens`
   downloads the file the lens document locates and checks its SHA-256 against the profile's.
3. **Recompute the directions** from the base and the verified lens; the control's from the
   record's ``k`` and ``seed``.
4. **Prepare both** patches in memory and validate them (R1: nothing is published until the fold
   AND its control are known to build).
5. **Publish** each checkpoint atomically, its ``fold.json`` record file written with it; then the
   rows. A failure while publishing removes whatever of the pair landed, so a fold is never on
   disk without its control.

A refusal after step 1 records a ``refused`` row with its code; anything else records
``interrupted`` (after a rollback) and re-raises, unless BOTH checkpoints and their record files
are already on disk (only the rows failed), which then records both ``written`` (an
``interrupted`` row would deny a complete pair).
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from core.errors import Refusal, refuse
from core.logging import configure_logging
from core.runtime_settings import effective_settings
from workers.celery_app import QUEUE_DEFAULT, celery_app

log = logging.getLogger(__name__)

TASK_FOLD = "miforge.fold.write"
#: The queue the fold runs on: CPU arithmetic, no card (Q-T1 (a)).
FOLD_QUEUE = QUEUE_DEFAULT


def new_fold_id() -> str:
    return "fold_" + secrets.token_hex(6)


@celery_app.task(name=TASK_FOLD, queue=FOLD_QUEUE)  # type: ignore[untyped-decorator]
def fold_intervention(request: dict[str, Any]) -> dict[str, Any]:
    """Perform one fold. ``request``: ``fold_id``, ``base_checkpoint``, ``lens_slug``,
    ``intervention_record_id``, ``profile_id`` (the route's validated body)."""
    configure_logging(effective_settings().log_level)
    from db.session import session_scope

    with session_scope() as session:
        return perform(session, request)


def perform(
    session: Any,
    request: Mapping[str, Any],
    *,
    reads: Any = None,
    download: Callable[[Any], Path] | None = None,
    root: Path | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """The task's body; ``reads``, ``download`` and ``root`` are seams for the tests."""
    from services import fold_record
    from training.runtypes import fold as fold_module

    inputs = read_inputs(session, request, reads=reads or _Reads(), root=root)
    planned = fold_module.plan(
        gate=inputs["gate"],
        record=inputs["record"],
        record_lens_sha256=inputs["record_lens_sha256"],
        profile=inputs["profile"],
        identity_comparison=inputs["identity"],
        facts=inputs["facts"],
    )
    if not planned.foldable:
        first = planned.refusals[0]
        raise refuse(
            first.code,
            first.message,
            refusals=[r.as_dict() for r in planned.refusals],
        )
    assert planned.scope is not None
    fold_id = str(request["fold_id"])
    control_id = new_fold_id()
    row = _row(inputs, planned.scope, fold_id=fold_id, role="fold")
    control_base = replace(row, id=control_id, role="control", control_of=fold_id)
    try:
        written = _write_both(
            inputs,
            planned.scope,
            rows={"fold": row, "control": control_base},
            download=download,
            root=root,
            created_at=created_at,
        )
        fold_row, control_row = written["fold_row"], written["control_row"]
        for r in (fold_row, control_row):
            fold_record.record(session, r)
        _index_pair(session, (fold_id, control_id), root=root)
        session.commit()
    except Refusal as exc:
        session.rollback()
        fold_record.record(session, replace(row, outcome="refused", refusal_code=exc.code))
        session.commit()
        raise
    except BaseException:
        session.rollback()
        _record_interrupt(session, row, control_base, root=root)
        raise
    return {
        "fold_id": fold_id,
        "control_id": control_id,
        "outcome": "written",
        "checkpoint": fold_row.checkpoint_name,
        "control_checkpoint": control_row.checkpoint_name,
        "equivalence": "unproven",
    }


class _Reads:
    """The production reads, through the clients (IC-2: the gate only from miWorkbench)."""

    def gate(self, slug: str) -> dict[str, Any] | None:
        from clients.miworkbench import read_jlens_gate

        return read_jlens_gate(slug)

    def records(self, slug: str) -> dict[str, Any]:
        from clients.miworkbench import read_intervention_records

        return read_intervention_records(slug)

    def lens_document(self, slug: str) -> dict[str, Any]:
        from clients.miworkbench import read_lens_document

        return read_lens_document(slug)

    def publications(self, slug: str) -> list[dict[str, Any]]:
        from clients.miworkbench import read_lens_publications

        return read_lens_publications(slug)

    def profile(self, profile_id: str) -> dict[str, Any] | None:
        from clients.miserver import jlens_profile

        return jlens_profile(profile_id)


def read_inputs(
    session: Any, request: Mapping[str, Any], *, reads: Any, root: Path | None
) -> dict[str, Any]:
    """Every fact the plan needs, read now."""
    from core.canonical import sha256_of
    from services import weights_identity
    from services.reindex import resolve_checkpoint
    from training.runtypes import fold as fold_module
    from wsp.weight_ops.st_io import read_safetensors

    slug = str(request["lens_slug"])
    profile = reads.profile(str(request["profile_id"]))
    if profile is None:
        raise refuse(
            "fold_miserver_not_configured",
            "The inference server's URL is unset, so the profile cannot be read.",
        )
    records = reads.records(slug)
    record = fold_module.find_record(
        list(records.get("records") or []), str(request["intervention_record_id"])
    )
    document = reads.lens_document(slug)
    from services.checkpoints import manifest as manifest_module
    from services.folds import guard as fold_guard
    from services.folds.pack_base import resolve_pack_base

    if request.get("pack_id"):
        # D-026-P1: a pack fold's base is the pack's newest checkpoint, resolved now.
        base_name = resolve_pack_base(session, str(request["pack_id"]))
    else:
        base_name = str(request["base_checkpoint"])
    resolved = resolve_checkpoint(session, base_name, root=root)
    base_dir = _checkpoint_root(root) / str(resolved["path"])
    # FR-026.14 (review 2, finding 1): an unproven or failed fold, or a folded control, is no
    # fold's base either, on the checkpoint path and the pack path alike.
    fold_guard.require_proven(
        manifest_module.read(base_dir),
        base_dir,
        use="a pack fold's base" if request.get("pack_id") else "a fold's base",
    )
    base = read_safetensors(base_dir / "model.safetensors")
    return {
        "slug": slug,
        "pack_id": request.get("pack_id") or None,
        "gate": reads.gate(slug),
        "record": record,
        "record_lens_sha256": records.get("lens_sha256"),
        "profile": profile,
        "profile_sha256": sha256_of(profile),
        "document": document,
        # Read lazily: only a jacobian_pullback profile fetches the lens (F7: from publications).
        "publications": lambda: reads.publications(slug),
        "identity": weights_identity.compare(
            document.get("weights_identity"), weights_identity.identity_for_checkpoint(base_dir)
        ),
        "base_dir": base_dir,
        "base_name": str(resolved["name"]),
        "base_weights_sha256": str(resolved["weights_sha256"]),
        "base": base,
        "facts": fold_module.ModelFacts.read(base_dir, list(base)),
    }


def _index_pair(session: Any, fold_ids: tuple[str, str], *, root: Path | None) -> None:
    """Index both new checkpoints (as a save does), so each is a checkpoint by name at once - the
    equivalence session, the checkpoint list and the guard resolve it without a reindex."""
    from services.checkpoints.index import upsert_from_manifest
    from services.checkpoints.paths import checkpoint_dir

    for fid in fold_ids:
        upsert_from_manifest(session, checkpoint_dir(fid, 0, root=root), root=root)


def reads_publications(inputs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The publications read with the other inputs (only a lens-reading profile needs them)."""
    return list(inputs["publications"]())


def _checkpoint_root(root: Path | None) -> Path:
    if root is not None:
        return Path(root)
    from core.config import get_settings

    return Path(get_settings().checkpoint_root)


def _row(inputs: Mapping[str, Any], scope: Any, *, fold_id: str, role: str) -> Any:
    from services.fold_record import FoldRow
    from training.runtypes import fold as fold_module

    record = inputs["record"]
    return FoldRow(
        id=fold_id,
        base_checkpoint_name=inputs["base_name"],
        base_weights_sha256=inputs["base_weights_sha256"],
        intervention_record_id=fold_module.record_id(record),
        profile_id=str(inputs["profile"].get("id")),
        profile_sha256=inputs["profile_sha256"],
        lens_sha256=str(inputs["profile"].get("lens_sha256")),
        gate_decision=str(inputs["gate"]["decision"]),
        gate_record_digest=fold_module.gate_record_digest(inputs["gate"]),
        primitive=scope.primitive,
        layer_scope=scope.as_dict(),
        role=role,
        outcome="refused",
        pack_id=inputs.get("pack_id"),
    )


def _write_both(
    inputs: Mapping[str, Any],
    scope: Any,
    *,
    rows: Mapping[str, Any],
    download: Callable[[Any], Path] | None,
    root: Path | None,
    created_at: str | None,
) -> dict[str, Any]:
    """Compute and validate BOTH direction sets and patches, then publish the fold and its
    control, each with its ``fold.json``. A failure while publishing removes what landed."""
    from services import fold_record
    from services.checkpoints.paths import checkpoint_dir, run_dir
    from training.runtypes import fold as fold_module
    from training.runtypes import fold_directions, fold_lens

    profile = inputs["profile"]
    # R1 nit: only a pull-back reads the lens matrix; the digest check stays wherever it is used.
    lens_path: Path | None = None
    if profile.get("direction_basis") == "jacobian_pullback":
        location = fold_lens.lens_location(
            reads_publications(inputs), inputs["profile"].get("lens_sha256"), inputs["slug"]
        )
        lens_path = fold_lens.fetch_lens(profile, location, download=download)
    orthonormal = scope.primitive != "coordinate_swap"
    directions = fold_directions.directions_for(
        profile, inputs["base"], layers=scope.layers, lens_path=lens_path, orthonormal=orthonormal
    )
    control = fold_directions.control_directions(
        directions.shape[0], inputs["record"], orthonormal=orthonormal
    )
    intervention = fold_module.Intervention(
        lens_sha256=str(profile["lens_sha256"]).lower(),
        gate=inputs["gate"],
        primitive=scope.primitive,
        layer_scope=scope.as_dict(),
        intervention_record_id=fold_module.record_id(inputs["record"]),
        profile_id=str(profile.get("id")),
        profile_sha256=inputs["profile_sha256"],
    )
    stamp = created_at or _now()
    prepared = {
        role: fold_module.prepare_fold(
            inputs["base_dir"],
            fold_id=rows[role].id,
            role=role,
            scope=scope,
            facts=inputs["facts"],
            directions=dirs,
            intervention=intervention,
            created_at=stamp,
            base=inputs["base"],
        )
        for role, dirs in (("fold", directions), ("control", control))
    }
    out: dict[str, Any] = {}
    try:
        for role in ("fold", "control"):
            fid = rows[role].id
            written = fold_module.publish_fold(
                prepared[role],
                dest=checkpoint_dir(fid, 0, root=root),
                patch_dest=run_dir(fid, root=root) / "patch",
                created_at=stamp,
            )
            final = replace(
                rows[role],
                outcome="written",
                checkpoint_name=str(written.manifest["name"]),
                patch_digest=written.patch_sha256,
            )
            fold_record.write_record_file(run_dir(fid, root=root), final)
            out[role], out[f"{role}_row"] = written, final
    except BaseException:
        _remove_pair(rows, root=root)
        raise
    return out


def _remove_pair(rows: Mapping[str, Any], *, root: Path | None) -> None:
    """Remove every published part of the pair, so a fold is never on disk without its control."""
    import shutil

    from services.checkpoints.paths import run_dir

    for row in rows.values():
        directory = run_dir(row.id, root=root)
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _record_interrupt(session: Any, row: Any, control_row: Any, *, root: Path | None) -> None:
    """``interrupted``; or both rows ``written`` when the fold AND its control, each with its
    record file, are complete on disk (only the rows failed). Anything less is removed first."""
    from services import fold_record
    from services.checkpoints import manifest as manifest_module
    from services.checkpoints.paths import checkpoint_dir, run_dir

    try:
        landed = []
        for r in (row, control_row):
            directory = checkpoint_dir(r.id, 0, root=root)
            found = None
            if (directory / manifest_module.MANIFEST_NAME).is_file():
                found = fold_record.row_from_disk(
                    manifest_module.read(directory), run_dir(r.id, root=root)
                )
            landed.append(found)
        if all(landed):
            for found in landed:
                assert found is not None
                fold_record.record(session, found)
        else:
            _remove_pair({"fold": row, "control": control_row}, root=root)
            fold_record.record(session, replace(row, outcome="interrupted"))
        session.commit()
    except Exception:
        log.exception(
            "an interrupted fold could not be recorded; no row was written",
            extra={"code": "fold_outcome_unrecordable", "fold_id": row.id},
        )


__all__ = ["FOLD_QUEUE", "TASK_FOLD", "fold_intervention", "new_fold_id", "perform"]
