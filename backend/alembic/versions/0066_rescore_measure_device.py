"""Where a re-score's practice measure ran (2026-12-27).

Revision ID: 0066_rescore_measure_device
Revises: 0065_run_start_phases
Create Date: 2026-12-27

* ``mf_wsp_rescore_jobs.measure_device`` - ``{kind, gpu_uuid, name}``: ``cpu`` (the numpy
  evaluator) or the CUDA card, by UUID, that scored the practice rows for the selection-matched
  controls (``wsp.practice_device``). Written by ``wsp.rescore_jobs.execute`` before the work
  starts; read by ``GET /wsp/rescore-jobs/{id}`` and ``forge_wsp_get_rescore``.

Additive and nullable (null = a job from before the column, or one no worker has taken): neither
engine rebuilds a table, and the downgrade drops the column.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0066_rescore_measure_device"
down_revision: str | None = "0065_run_start_phases"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column(
        "mf_wsp_rescore_jobs",
        sa.Column(
            "measure_device",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("mf_wsp_rescore_jobs", "measure_device")
