"""An evaluate that waited on a replay is remembered and run by miForge (debt 2026-12-23).

Revision ID: 0057_wsp_evaluate_requested
Revises: 0056_run_peak_memory
Create Date: 2026-12-23

* ``mf_wsp_evaluate_requests`` (candidate_id, request_sha256, requested_at) - an evaluate refused
  ``wsp_candidate_reproduction_pending``; ``evaluate.run_requested`` (beat
  ``wsp-evaluate-requested``) evaluates the candidate once the replay settles and deletes the row.
  A work queue, so not one of the append-only WSP tables (``mf_wsp_candidates`` is one).

Additive: a new table; the downgrade drops it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0057_wsp_evaluate_requested"
down_revision: str | None = "0056_run_peak_memory"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_table(
        "mf_wsp_evaluate_requests",
        sa.Column(
            "candidate_id",
            sa.String(17),
            sa.ForeignKey("mf_wsp_candidates.candidate_id"),
            primary_key=True,
        ),
        sa.Column("request_sha256", sa.String(64), nullable=False),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("mf_wsp_evaluate_requests")
