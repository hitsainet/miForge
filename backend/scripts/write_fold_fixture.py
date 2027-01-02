"""Write the fixture fold (feature 026, FR-026.16, FTASKS 3.5) under ``docs/schemas/examples/fold``.

The base is 024's committed fixture checkpoint (``examples/weights-identity/checkpoint``). The fold
is a write-level projective ablation at layer 0 along the ``unembedding_row_mean_unit`` direction
of token ids 1 and 2; the control is the size-matched random direction of ``k = 1``, ``seed = 7``.
Both are written by the production writer (:func:`training.runtypes.fold.write_fold`).

Usage::

    PYTHONPATH=backend/src python backend/scripts/write_fold_fixture.py docs/schemas/examples/fold
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from training.runtypes import fold, fold_directions
from wsp.weight_ops.st_io import read_safetensors

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "docs" / "schemas" / "examples" / "weights-identity" / "checkpoint"
TOKEN_IDS = (1, 2)
RECORD = {"recipe": "fixture", "control": {"k": 1, "seed": 7}, "control_outcome": {"excess": 0.0}}
GATE = {"decision": "go", "gate": {"state": "go"}, "decided_at": "2026-12-19T00:00:00Z"}
CREATED_AT = "2026-12-19T00:00:00Z"
FOLD_ID = "fold_f1f1f1f1f1f1"
CONTROL_ID = "fold_c0c0c0c0c0c0"
SCOPE = fold.Scope(kind="write", layers=(0,), positions="all", primitive="projective_ablation")
PROFILE = {
    "id": "jp_fixture00001",
    "direction_basis": "unembedding_row_mean_unit",
    "tokens": [{"token": "fixture", "ids": list(TOKEN_IDS), "role": "target"}],
}


def directions() -> tuple[object, object]:
    base = read_safetensors(BASE / "model.safetensors")
    d = fold_directions.directions_for(
        PROFILE, base, layers=SCOPE.layers, lens_path=None, orthonormal=True
    )
    c = fold_directions.control_directions(d.shape[0], RECORD, orthonormal=True)
    return d, c


def intervention() -> fold.Intervention:
    return fold.Intervention(
        lens_sha256="0" * 64,
        gate=GATE,
        primitive=SCOPE.primitive,
        layer_scope=SCOPE.as_dict(),
        intervention_record_id=fold.record_id(RECORD),
        profile_id=PROFILE["id"],
        profile_sha256="0" * 64,
    )


def write(out: Path) -> None:
    facts = fold.ModelFacts.read(BASE, list(read_safetensors(BASE / "model.safetensors")))
    d, c = directions()
    with tempfile.TemporaryDirectory() as tmp:
        for role, fid, dirs in (("fold", FOLD_ID, d), ("control", CONTROL_ID, c)):
            dest = out / role
            if dest.exists():
                shutil.rmtree(dest)
            fold.write_fold(
                BASE,
                fold_id=fid,
                role=role,
                scope=SCOPE,
                facts=facts,
                directions=dirs,
                intervention=intervention(),
                dest=dest,
                patch_dest=Path(tmp) / fid,
                created_at=CREATED_AT,
            )
    # The writer points a ``latest`` link at the newest step directory; a fixture has none.
    (out / "latest").unlink(missing_ok=True)


if __name__ == "__main__":
    write(Path(sys.argv[1]))
