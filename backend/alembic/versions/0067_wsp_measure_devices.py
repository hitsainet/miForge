"""Where the two small WSP measures ran (2026-12-27, debt item 9).

Revision ID: 0067_wsp_measure_devices
Revises: 0066_rescore_measure_device
Create Date: 2026-12-27

* ``mf_wsp_runs.practice_device`` - ``{kind, gpu_uuid, name}``: where the editor run's practice
  check (``wsp.runs.qualify_measured``, the practice-validation AUROC against the parent) ran:
  ``cpu`` or the CUDA card, by UUID. Null on runs from before it and when no check ran.
* ``mf_wsp_bundles.parity_device`` - the same shape, for the bundle import's parity check
  (``wsp.bundles.check_files``). Null before it, and on a lens bundle.

Both measures try the card ``WSP_MEASURE_GPU`` names without waiting and fall back to the CPU.
Additive and nullable: neither engine rebuilds a table, and the downgrade drops the columns.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0067_wsp_measure_devices"
down_revision: str | None = "0066_rescore_measure_device"
branch_labels: str | None = None
depends_on: str | None = None


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.add_column("mf_wsp_runs", sa.Column("practice_device", _json(), nullable=True))
    op.add_column("mf_wsp_bundles", sa.Column("parity_device", _json(), nullable=True))


def downgrade() -> None:
    op.drop_column("mf_wsp_bundles", "parity_device")
    op.drop_column("mf_wsp_runs", "practice_device")
