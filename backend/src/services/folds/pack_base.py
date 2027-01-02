"""D-026-P1: a pack fold - a fold whose base is resolved through a pack version.

A pack holds references to parts, never weights (``packs/definition.py``), so a pack names its base
model only through the runs defined on it: ``mf_runs.pack_id`` names the pack version (an
``mf_packs`` row) a run read. A pack fold's base is therefore **the newest checkpoint written by any
run defined on that pack version** (``mf_checkpoints`` by ``created_at``, then ``step``), excluding
fold and control checkpoints (``fold_id`` set): the weights the pack's training last produced. It
is resolved when the fold is planned, again at the request's preflight and again in the task (IC-1),
and the name it resolved to is recorded as the fold's ``base_checkpoint_name`` beside its
``pack_id``; the folded checkpoint's manifest names that base as its ``parent`` exactly as a
checkpoint-path fold does. The resolved base passes the same ``fold_not_proven`` guard as any base.

Refusals: ``fold_pack_not_found`` (no such pack version), ``fold_pack_has_no_checkpoint`` (no run
on it wrote a checkpoint).
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa

from core.errors import refuse

PACK_NOT_FOUND = "fold_pack_not_found"
PACK_HAS_NO_CHECKPOINT = "fold_pack_has_no_checkpoint"


def resolve_pack_base(session: Any, pack_id: str) -> str:
    """The qualified name of the pack version's base checkpoint (see the module docstring)."""
    from models.checkpoint import Checkpoint
    from models.pack import Pack
    from models.run import Run

    if session.get(Pack, pack_id) is None:
        raise refuse(PACK_NOT_FOUND, f"No pack version {pack_id!r} is registered.", pack_id=pack_id)
    row = session.execute(
        sa.select(Checkpoint.name)
        .join(Run, Run.id == Checkpoint.run_id)
        .where(Run.pack_id == pack_id, Checkpoint.fold_id.is_(None))
        .order_by(Checkpoint.created_at.desc(), Checkpoint.step.desc(), Checkpoint.name.desc())
        .limit(1)
    ).first()
    if row is None:
        raise refuse(
            PACK_HAS_NO_CHECKPOINT,
            f"No run defined on pack version {pack_id!r} has written a checkpoint, so the pack "
            "names no base to fold into. Run the pack, or fold a checkpoint by name.",
            pack_id=pack_id,
        )
    return str(row.name)
