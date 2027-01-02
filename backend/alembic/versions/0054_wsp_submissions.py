"""WSP submissions and the ``abstained`` stop (016 FR-016.56, WR-47, D34; FTASKS 31.5).

Revision ID: 0054_wsp_submissions
Revises: 0053_wsp_verdict_out_of_scope
Create Date: 2026-12-19

* ``mf_wsp_submissions`` - one row per candidate a session kept (every submit and labelled
  checkpoint, FR-018.27's ``submissions/``), written by the intake once each patch is VERIFIED
  against the stored parent: its order, kind, patch sha256, practice-validation gain over the
  parent, update norm, whether it is admissible (and why not), whether it is the editor's pick and
  whether miForge kept it as the run's result. Appended once per run; never updated.
* ``mf_wsp_runs.stop_reason`` gains ``abstained`` (a session that submitted nothing admissible,
  distinct from ``submitted``). PostgreSQL swaps the CHECK in place. SQLite rebuilds the table by
  SQLite's own twelve-step procedure from ``sqlite_master`` (the table's SQL with only that CHECK's
  list changed, every row copied, every index recreated from its own SQL), with foreign keys off
  and checked before they come back on, because SQLAlchemy does not reflect SQLite CHECKs (0039).
  **The downgrade refuses while any run reads ``abstained``** and names the count.
"""

from __future__ import annotations

import re

import sqlalchemy as sa
from alembic import op

revision: str = "0054_wsp_submissions"
down_revision: str | None = "0053_wsp_verdict_out_of_scope"
branch_labels: str | None = None
depends_on: str | None = None

TABLE = "mf_wsp_submissions"
CHECK = "ck_mf_wsp_runs_stop_reason_known"
OLD_LIST = (
    "'submitted', 'answered', 'max_steps', 'token_budget', 'cost_budget', 'time_budget', "
    "'interrupted', 'error', 'gateway_refused', 'worker_lost', 'cancelled'"
)
NEW_LIST = OLD_LIST + ", 'abstained'"
NEW_VALUE = "abstained"


def _pg_set(values: str) -> None:
    # ``op.f``: the name is already final. A bare name goes through the metadata's naming
    # convention (``ck_%(table_name)s_%(constraint_name)s``) and doubles the prefix, so PostgreSQL
    # was asked to drop ``ck_mf_wsp_runs_ck_mf_wsp_runs_...`` (batch 2026-12-19; 0048's pattern).
    op.drop_constraint(op.f(CHECK), "mf_wsp_runs", type_="check")
    op.create_check_constraint(
        op.f(CHECK),
        "mf_wsp_runs",
        f"stop_reason IS NULL OR stop_reason IN ({values})",
    )


def _sqlite_set(old: str, new: str) -> None:
    bind = op.get_bind()
    sql = bind.execute(
        sa.text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'mf_wsp_runs'")
    ).scalar_one()
    marker = f"CONSTRAINT {CHECK} CHECK (stop_reason IS NULL OR stop_reason IN ({old}))"
    if sql.count(marker) != 1:
        raise RuntimeError(f"mf_wsp_runs' {CHECK} is not the expected list; nothing changed.")
    indexes = [
        row[0]
        for row in bind.execute(
            sa.text(
                "SELECT sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'mf_wsp_runs' "
                "AND sql IS NOT NULL"
            )
        )
    ]
    rebuilt, named = re.subn(
        r'^CREATE TABLE "?mf_wsp_runs"?',
        "CREATE TABLE mf_wsp_runs__0054",
        sql.replace(marker, marker.replace(f"({old})", f"({new})")),
        count=1,
    )
    if named != 1:
        raise RuntimeError("mf_wsp_runs' CREATE TABLE statement is not the expected form.")
    enforced = _pragma("foreign_keys")
    op.execute("PRAGMA foreign_keys = OFF")
    if _pragma("foreign_keys"):
        raise RuntimeError(
            "0054_wsp_submissions cannot rebuild mf_wsp_runs on SQLite inside a transaction that "
            "enforces foreign keys: PRAGMA foreign_keys = OFF did not take. Run the migration on "
            "its own connection."
        )
    op.execute(rebuilt)
    op.execute("INSERT INTO mf_wsp_runs__0054 SELECT * FROM mf_wsp_runs")
    op.execute("DROP TABLE mf_wsp_runs")
    op.execute("ALTER TABLE mf_wsp_runs__0054 RENAME TO mf_wsp_runs")
    for index in indexes:
        op.execute(index)
    broken = bind.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    if broken:
        raise RuntimeError(f"0054_wsp_submissions left broken foreign keys: {broken[:5]}")
    if enforced:
        # 0039's measured order: commit the finished rebuild, then enforce foreign keys again.
        dbapi = bind.connection.dbapi_connection
        if dbapi is not None and dbapi.in_transaction:
            dbapi.commit()
        op.execute("PRAGMA foreign_keys = ON")
        if not _pragma("foreign_keys"):
            raise RuntimeError("0054_wsp_submissions could not enforce foreign keys again")


def _pragma(name: str) -> object:
    return op.get_bind().exec_driver_sql(f"PRAGMA {name}").scalar()


def _set(old: str, new: str) -> None:
    if op.get_bind().dialect.name == "postgresql":
        _pg_set(new)
    else:
        _sqlite_set(old, new)


def upgrade() -> None:
    op.create_table(
        "mf_wsp_submissions",
        sa.Column("run_id", sa.String(length=16), nullable=False),
        sa.Column("candidate_order", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("label", sa.String(length=64), nullable=True),
        sa.Column("patch_sha256", sa.String(length=64), nullable=True),
        sa.Column("content_sha256", sa.String(length=64), nullable=True),
        sa.Column("changed_entries", sa.Integer(), nullable=False),
        sa.Column("practice_gain", sa.Float(), nullable=True),
        sa.Column("update_norm", sa.Float(), nullable=True),
        sa.Column("admissible", sa.Boolean(), nullable=False),
        sa.Column("reason", sa.String(length=300), nullable=True),
        sa.Column("editor_pick", sa.Boolean(), nullable=False),
        sa.Column("kept", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "candidate_order > 0", name=op.f("ck_mf_wsp_submissions_order_positive")
        ),
        sa.CheckConstraint(
            "kind IN ('submit', 'checkpoint')", name=op.f("ck_mf_wsp_submissions_kind_known")
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["mf_wsp_runs.run_id"],
            name=op.f("fk_mf_wsp_submissions_run_id_mf_wsp_runs"),
        ),
        sa.PrimaryKeyConstraint("run_id", "candidate_order", name=op.f("pk_mf_wsp_submissions")),
    )
    _set(OLD_LIST, NEW_LIST)


def downgrade() -> None:
    in_use = (
        op.get_bind()
        .execute(
            sa.text("SELECT COUNT(*) FROM mf_wsp_runs WHERE stop_reason = :v"), {"v": NEW_VALUE}
        )
        .scalar_one()
    )
    if in_use:
        raise RuntimeError(
            f"{in_use} WSP run(s) stopped {NEW_VALUE}; the downgrade would make them invalid. "
            "Delete them first."
        )
    _set(NEW_LIST, OLD_LIST)
    op.drop_table(TABLE)
