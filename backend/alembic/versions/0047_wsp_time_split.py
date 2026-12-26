"""WSP time split: where a run's seconds went (gap 9, E7 K1 ``wsp_85e19f679756``, 2026-12-18).

Revision ID: 0047_wsp_time_split
Revises: 0046_enh018_math_fixes
Create Date: 2026-12-18

* ``mf_wsp_runs.time_split`` - the session's ``result.json`` ``time_split`` (seconds in editor
  requests, in programs, in measurements, in the whole session) and its ``submitted_measured``
  line (whether the submitted weights were measured, how long it took, or the time left and
  needed when there was none), as the intake stored them. miForge's own: served in the run list
  rows and ``GET /wsp/runs/{id}/record``, never in ``run_document``. Null on every run taken in
  before this migration and on a session that does not write it.

Additive and nullable: neither engine rebuilds a table; the downgrade drops the column (no
document carries it).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0047_wsp_time_split"
down_revision: str | None = "0046_enh018_math_fixes"
branch_labels: str | None = None
depends_on: str | None = None

#: What ``models.approval.NullableJson`` renders: JSON on SQLite, JSONB on PostgreSQL.
JSON_TYPE = sa.JSON(none_as_null=True).with_variant(
    postgresql.JSONB(none_as_null=True), "postgresql"
)


def upgrade() -> None:
    op.add_column("mf_wsp_runs", sa.Column("time_split", JSON_TYPE, nullable=True))


def downgrade() -> None:
    op.drop_column("mf_wsp_runs", "time_split")
