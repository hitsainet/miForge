"""A re-score runs as a queued job, followed to its outcome (2026-12-26).

Revision ID: 0064_wsp_rescore_jobs
Revises: 0063_base_save_action
Create Date: 2026-12-26

``mf_wsp_rescore_jobs``: one row per queued ``POST /wsp/candidates/{id}/rescore``, which the
``miforge.wsp.rescore`` task moves ``queued -> running -> done | failed`` with its phase, counts,
verdict or refusal. Found live 2026-12-26: the re-score ran inside the API request (uvicorn at
~3000 % CPU for minutes; the MCP call timed out at 60 s with no progress anywhere). A partial
unique index allows one in-flight row per (candidate, re-score digest). Additive: a new table on
both engines; the downgrade drops it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0064_wsp_rescore_jobs"
down_revision: str | None = "0063_base_save_action"
branch_labels: str | None = None
depends_on: str | None = None

TABLE = "mf_wsp_rescore_jobs"
_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
_IN_FLIGHT = sa.text("state IN ('queued', 'running')")


def upgrade() -> None:
    op.create_table(
        "mf_wsp_rescore_jobs",
        sa.Column("job_id", sa.String(length=40), nullable=False),
        sa.Column("candidate_id", sa.String(length=17), nullable=False),
        sa.Column("request_sha256", sa.String(length=64), nullable=False),
        sa.Column("of_request_sha256", sa.String(length=64), nullable=False),
        sa.Column("body", _JSON, nullable=False),
        sa.Column("settings", _JSON, nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("phase", sa.Text(), nullable=False),
        sa.Column("step_done", sa.Integer(), nullable=True),
        sa.Column("step_total", sa.Integer(), nullable=True),
        sa.Column("task_id", sa.String(length=64), nullable=True),
        sa.Column("verdict_id", sa.String(length=40), nullable=True),
        sa.Column("verdict_value", sa.String(length=16), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "state IN ('queued', 'running', 'done', 'failed')",
            name=op.f("ck_mf_wsp_rescore_jobs_state_known"),
        ),
        sa.ForeignKeyConstraint(
            ["candidate_id"],
            ["mf_wsp_candidates.candidate_id"],
            name=op.f("fk_mf_wsp_rescore_jobs_candidate_id_mf_wsp_candidates"),
        ),
        sa.PrimaryKeyConstraint("job_id", name=op.f("pk_mf_wsp_rescore_jobs")),
    )
    op.create_index(
        "uq_mf_wsp_rescore_jobs_in_flight",
        TABLE,
        ["candidate_id", "request_sha256"],
        unique=True,
        sqlite_where=_IN_FLIGHT,
        postgresql_where=_IN_FLIGHT,
    )
    op.create_index("ix_mf_wsp_rescore_jobs_candidate", TABLE, ["candidate_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_mf_wsp_rescore_jobs_candidate", table_name=TABLE)
    op.drop_index("uq_mf_wsp_rescore_jobs_in_flight", table_name=TABLE)
    op.drop_table(TABLE)
