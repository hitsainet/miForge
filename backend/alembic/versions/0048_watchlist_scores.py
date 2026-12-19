"""Watchlist scores in a run (feature 027, FR-027.5, FR-027.7; FTDD Q-T2, IC-1; 2026-12-18).

Revision ID: 0048_watchlist_scores
Revises: 0047_wsp_time_split
Create Date: 2026-12-18

* ``mf_watchlist_scores`` - one row per concept per scored boundary (cadenced or ad hoc), rebuilt
  from the run log's ``watchlist`` blocks by ``reindex``. Its own table because a watchlist score
  is on an unbounded scale and ``mf_scores.score`` is CHECKed to [0, 1].
* ``mf_watchlist_score_requests`` - an operator's ad-hoc watchlist score, asked for through the API
  and consumed by the worker at its next boundary (FR-027.9; 027 review R1 #3).
* ``mf_runs.ck_mf_runs_stop_reason_known`` widened by ``watchlist_limit``, the sixth stop reason
  (D43). In the same revision as the enum, the registration and the precedence entry (IC-1).

**Widening a CHECK on SQLite without a table rebuild.** ``mf_runs`` is referenced by many
foreign keys and a ``batch_alter_table`` rebuild needs a ``copy_from`` describing every column,
CHECK and index the table has accumulated (SQLite does not reflect CHECKs). Widening a CHECK
changes no stored row, so this revision uses SQLite's documented procedure for a schema change
that does not affect on-disk content (sqlite.org/lang_altertable.html, section 7): rewrite the
``CREATE TABLE`` text in ``sqlite_schema`` under ``writable_schema``, bump ``schema_version``, and
run ``integrity_check``. The rewrite refuses unless the old list occurs exactly once. PostgreSQL
drops and re-creates the named constraint.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0048_watchlist_scores"
down_revision: str | None = "0047_wsp_time_split"
branch_labels: str | None = None
depends_on: str | None = None

_CHECK = "ck_mf_runs_stop_reason_known"
_FIVE = "'step_count','test_threshold','retention_floor','loss_plateau','operator_stop'"
_SIX = f"{_FIVE},'watchlist_limit'"


def _set_stop_reasons(old: str, new: str) -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        # op.f: the name is already final. Without it the metadata's naming convention prefixes
        # it a second time (ck_mf_runs_ck_mf_runs_...), which only PostgreSQL ever executes.
        op.drop_constraint(op.f(_CHECK), "mf_runs", type_="check")
        op.create_check_constraint(
            op.f(_CHECK), "mf_runs", f"stop_reason IS NULL OR stop_reason IN ({new})"
        )
        return
    sql = bind.execute(
        sa.text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'mf_runs'")
    ).scalar_one()
    # The list as SQLite stored it may carry spaces after commas; match it either way.
    candidates = [old, old.replace(",", ", ")]
    hits = [c for c in candidates if sql.count(f"IN ({c})") == 1]
    if len(hits) != 1:
        raise RuntimeError(
            "mf_runs's stop_reason CHECK is not in the expected form; refusing to rewrite it"
        )
    rewritten = sql.replace(f"IN ({hits[0]})", f"IN ({new})")
    version = bind.execute(sa.text("PRAGMA schema_version")).scalar_one()
    bind.execute(sa.text("PRAGMA writable_schema = ON"))
    bind.execute(
        sa.text("UPDATE sqlite_master SET sql = :sql WHERE type = 'table' AND name = 'mf_runs'"),
        {"sql": rewritten},
    )
    bind.execute(sa.text(f"PRAGMA schema_version = {int(version) + 1}"))
    bind.execute(sa.text("PRAGMA writable_schema = OFF"))
    result = bind.execute(sa.text("PRAGMA integrity_check")).scalar_one()
    if result != "ok":
        raise RuntimeError(f"integrity_check after the CHECK rewrite answered {result!r}")


def upgrade() -> None:
    op.create_table(
        "mf_watchlist_scores",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("step", sa.Integer(), nullable=False),
        sa.Column("concept_index", sa.Integer(), nullable=False),
        sa.Column("concept", sa.Text(), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("scale", sa.Text(), nullable=False),
        sa.Column("n", sa.Integer(), nullable=False),
        sa.Column("lens_fresh", sa.Boolean(), nullable=False),
        sa.Column("lens_check", sa.String(length=16), nullable=False),
        sa.Column("out_of_cadence", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("watchlist_sha256", sa.String(length=64), nullable=False),
        sa.Column("lens_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("step >= 0", name=op.f("ck_mf_watchlist_scores_step_non_negative")),
        sa.CheckConstraint("n >= 1", name=op.f("ck_mf_watchlist_scores_n_at_least_one")),
        sa.CheckConstraint(
            "lens_check IN ('match', 'stale', 'not_checked')",
            name=op.f("ck_mf_watchlist_scores_lens_check_known"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_mf_watchlist_scores")),
    )
    op.create_index(
        "uq_mf_watchlist_scores_run_step_concept_cadence_at",
        "mf_watchlist_scores",
        ["run_id", "step", "concept_index", "out_of_cadence", "created_at"],
        unique=True,
    )
    op.create_index(
        "ix_mf_watchlist_scores_run_concept_step",
        "mf_watchlist_scores",
        ["run_id", "concept_index", "step"],
    )
    op.create_table(
        "mf_watchlist_score_requests",
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False, server_default="1"),
        sa.CheckConstraint(
            "request_count >= 1",
            name=op.f("ck_mf_watchlist_score_requests_request_count_positive"),
        ),
        sa.PrimaryKeyConstraint("run_id", name=op.f("pk_mf_watchlist_score_requests")),
    )
    _set_stop_reasons(_FIVE, _SIX)


def downgrade() -> None:
    bind = op.get_bind()
    stopped = bind.execute(
        sa.text("SELECT count(*) FROM mf_runs WHERE stop_reason = 'watchlist_limit'")
    ).scalar_one()
    if stopped:
        raise RuntimeError(
            f"{stopped} run(s) stopped with watchlist_limit; the narrower CHECK cannot hold "
            "them. Refusing to downgrade rather than rewriting a recorded stop reason."
        )
    _set_stop_reasons(_SIX, _FIVE)
    op.drop_table("mf_watchlist_score_requests")
    op.drop_index("ix_mf_watchlist_scores_run_concept_step", table_name="mf_watchlist_scores")
    op.drop_index(
        "uq_mf_watchlist_scores_run_step_concept_cadence_at", table_name="mf_watchlist_scores"
    )
    op.drop_table("mf_watchlist_scores")
