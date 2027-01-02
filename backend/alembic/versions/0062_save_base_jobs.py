"""A record of every requested save of a base model, and its outcome.

Revision ID: 0062_save_base_jobs
Revises: 0061_hf_token_test_repos
Create Date: 2026-12-25

``mf_save_base_jobs``: one row per ``POST /checkpoints/save-base`` that queued work, with its
status (queued, running, succeeded, failed), the checkpoint it wrote or the refusal it ended on.
A partial unique index allows one in-flight row per source, so a retried request returns the
save already queued instead of queuing another (found live 2026-12-25: a proxy timeout and a
retry queued two). Additive: a new table on both engines; the downgrade drops it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0062_save_base_jobs"
down_revision: str | None = "0061_hf_token_test_repos"
branch_labels: str | None = None
depends_on: str | None = None

_IN_FLIGHT = sa.text("status IN ('queued', 'running')")


def upgrade() -> None:
    op.create_table(
        "mf_save_base_jobs",
        sa.Column("id", sa.String(40), nullable=False),
        sa.Column("dedupe_key", sa.String(64), nullable=False),
        sa.Column("source_kind", sa.String(32), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("revision_requested", sa.String(256), nullable=True),
        sa.Column("revision_resolved", sa.String(256), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("task_id", sa.String(64), nullable=True),
        sa.Column("checkpoint", sa.String(200), nullable=True),
        sa.Column("run_id", sa.String(64), nullable=True),
        sa.Column("already_saved", sa.Boolean(), nullable=True),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_mf_save_base_jobs"),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_mf_save_base_jobs_status_known",
        ),
    )
    op.create_index(
        "uq_mf_save_base_jobs_in_flight",
        "mf_save_base_jobs",
        ["dedupe_key"],
        unique=True,
        sqlite_where=_IN_FLIGHT,
        postgresql_where=_IN_FLIGHT,
    )
    op.create_index("ix_mf_save_base_jobs_created_at", "mf_save_base_jobs", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_mf_save_base_jobs_created_at", table_name="mf_save_base_jobs")
    op.drop_index("uq_mf_save_base_jobs_in_flight", table_name="mf_save_base_jobs")
    op.drop_table("mf_save_base_jobs")
