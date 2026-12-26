"""Measured peak GPU memory on each run (operator decision 2026-12-20, "Measure, then refit").

Revision ID: 0056_run_peak_memory
Revises: 0055_wsp_reverdicts
Create Date: 2026-12-21

* ``mf_runs.peak_memory_allocated_bytes`` and ``peak_memory_reserved_bytes`` -
  ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved`` since the run started, written
  by ``training.run_driver`` on every exit and read by ``scripts/refit_activation_coefficient.py``
  to fit the budget guard's provisional activation coefficient.

Additive and nullable (null = not measured): neither engine rebuilds a table, and the
downgrade drops both columns.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0056_run_peak_memory"
down_revision: str | None = "0055_wsp_reverdicts"
branch_labels: str | None = None
depends_on: str | None = None

COLUMNS = ("peak_memory_allocated_bytes", "peak_memory_reserved_bytes")


def upgrade() -> None:
    for name in COLUMNS:
        op.add_column("mf_runs", sa.Column(name, sa.BigInteger(), nullable=True))


def downgrade() -> None:
    for name in reversed(COLUMNS):
        op.drop_column("mf_runs", name)
