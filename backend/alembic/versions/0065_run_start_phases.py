"""The start-up phases of a training run (2026-12-26, debt item 8).

Revision ID: 0065_run_start_phases
Revises: 0064_wsp_rescore_jobs
Create Date: 2026-12-26

* ``mf_runs.start_phases`` - the phases the worker passed through between taking the run and
  its first step (verifying the checkpoint, loading the model and tokenizer, preparing the
  run type, building the optimizer, taking steps), each with the time it began. Written by
  ``training.start_phases.record``; read by ``GET /runs/{id}`` and ``forge_get_run``. Until
  now a run showed nothing between submit and step 1 while a model loaded for minutes.

Additive and nullable (null = a run from before the column, or one no worker has taken):
neither engine rebuilds a table, and the downgrade drops the column.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0065_run_start_phases"
down_revision: str | None = "0064_wsp_rescore_jobs"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column(
        "mf_runs",
        sa.Column(
            "start_phases",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("mf_runs", "start_phases")
