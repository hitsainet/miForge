"""WSP A2, the editing loop's engine rows (feature 018 FTASKS 17.0/18.0; FR-018.26 to .34).

Revision ID: 0052_wsp_a2_loop
Revises: 0051_wsp_a2_controls
Create Date: 2026-12-18

Numbered 0052 at the A2 integration (2026-12-18), after 0051 (016 A2 controls).

* ``mf_wsp_runs.a2`` - the session's ``result.json`` ``a2`` block as the intake read it
  (``wsp.a2.a2_of``): N_eval used, the candidates and the editor's pick, the never-evaluated
  submissions, the fitting mode with the post-run scan, whether the transcript was hash-chained,
  and ``abstained``. miForge's own: the record read and list rows, never ``run_document``. Null on
  every run taken in before it.
* ``mf_wsp_experiment_log`` - the append-only experiment log (FR-018.32): one row per run of an
  experiment (``caller_ref``), offered to later sessions as quoted data only. ``UPDATE`` is
  refused by a trigger on both engines (``0028``'s pattern and message); ``DELETE`` is allowed so
  a purge can remove a run's history. ``run_id`` is not a foreign key for the same reason.

Additive: no table is rebuilt. The downgrade drops both.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0052_wsp_a2_loop"
down_revision: str | None = "0051_wsp_a2_controls"
branch_labels: str | None = None
depends_on: str | None = None

APPEND_ONLY_MESSAGE = "WSP append-only table: rows are never updated"
LOG = "mf_wsp_experiment_log"
JSON_TYPE = sa.JSON(none_as_null=True).with_variant(
    postgresql.JSONB(none_as_null=True), "postgresql"
)
#: ``db.base.JsonColumn``: JSON on SQLite, JSONB on PostgreSQL, not nullable.
ROW_TYPE = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.add_column("mf_wsp_runs", sa.Column("a2", JSON_TYPE, nullable=True))
    op.create_table(
        "mf_wsp_experiment_log",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("experiment", sa.String(length=128), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("run_id", sa.String(length=16), nullable=False),
        sa.Column("row", ROW_TYPE, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("seq > 0", name=op.f("ck_mf_wsp_experiment_log_seq_positive")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_mf_wsp_experiment_log")),
        sa.UniqueConstraint("experiment", "seq", name="uq_mf_wsp_experiment_log_experiment_seq"),
    )
    op.create_index(op.f("ix_mf_wsp_experiment_log_experiment"), LOG, ["experiment"])
    if op.get_bind().dialect.name == "postgresql":
        # ``mf_wsp_refuse_update`` is 0028's function.
        op.execute(
            f"CREATE TRIGGER {LOG}_no_update BEFORE UPDATE ON {LOG} "
            "FOR EACH ROW EXECUTE FUNCTION mf_wsp_refuse_update()"
        )
    else:
        op.execute(
            f"CREATE TRIGGER {LOG}_no_update BEFORE UPDATE ON {LOG} "
            f"BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY_MESSAGE}'); END"
        )


def downgrade() -> None:
    op.execute(
        f"DROP TRIGGER IF EXISTS {LOG}_no_update"
        + (f" ON {LOG}" if op.get_bind().dialect.name == "postgresql" else "")
    )
    op.drop_index(op.f("ix_mf_wsp_experiment_log_experiment"), table_name=LOG)
    op.drop_table(LOG)
    op.drop_column("mf_wsp_runs", "a2")
