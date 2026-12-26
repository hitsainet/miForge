"""WSP verdict ``out_of_scope`` (016 FR-016.61, WR-61, D34; FTASKS 32.1).

Revision ID: 0053_wsp_verdict_out_of_scope
Revises: 0052_wsp_a2_loop
Create Date: 2026-12-18

Numbered 0053 at the A2 integration (2026-12-18), after 0051 (016 A2 controls) and 0052 (018 A2
loop); 0048 to 0050 are assumed taken by features 025, 026 and 027. ``test_migration_chain.py``
pins the order.

``mf_wsp_verdicts``' value CHECK widens to admit ``out_of_scope`` (a verdict that found a change
outside the run's declared scope; ``improved`` is then not reachable). 0045's pattern: PostgreSQL
swaps the CHECK in place; SQLite rebuilds inside ``batch_alter_table`` with ``copy_from``. **The
downgrade refuses while any verdict uses the new value**, and names the count.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0053_wsp_verdict_out_of_scope"
down_revision: str | None = "0052_wsp_a2_loop"
branch_labels: str | None = None
depends_on: str | None = None

OLD_VALUES = (
    "value IN ('improved', 'not_significant', 'regressed', 'no_change', 'unmeasured', 'mixed')"
)
NEW_VALUES = (
    "value IN ('improved', 'not_significant', 'regressed', 'no_change', 'unmeasured', 'mixed', "
    "'out_of_scope')"
)
NEW_VALUE = "out_of_scope"
VALUE_CHECK = "ck_mf_wsp_verdicts_value_known"

_JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _mf_wsp_verdicts(values: str) -> sa.Table:
    """``mf_wsp_verdicts`` as it stands at ``0047`` (0028's columns plus 0046's label and its
    index), for ``copy_from``."""
    return sa.Table(
        "mf_wsp_verdicts",
        sa.MetaData(),
        sa.Column("verdict_id", sa.String(length=40), nullable=False),
        sa.Column("candidate_id", sa.String(length=17), nullable=False),
        sa.Column("request_sha256", sa.String(length=64), nullable=False),
        sa.Column("value", sa.String(length=16), nullable=False),
        sa.Column("document", _JSON, nullable=False),
        sa.Column("snapshot", sa.LargeBinary(), nullable=False),
        sa.Column("run_sha256", sa.String(length=64), nullable=False),
        sa.Column("scorer_owner", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("math_fix_version", sa.Text(), nullable=True),
        sa.CheckConstraint(values, name=VALUE_CHECK),
        sa.ForeignKeyConstraint(
            ["candidate_id"],
            ["mf_wsp_candidates.candidate_id"],
            name="fk_mf_wsp_verdicts_candidate_id_mf_wsp_candidates",
        ),
        sa.PrimaryKeyConstraint("verdict_id", name="pk_mf_wsp_verdicts"),
        sa.UniqueConstraint(
            "candidate_id", "request_sha256", name="uq_mf_wsp_verdicts_candidate_request"
        ),
        sa.Index("ix_mf_wsp_verdicts_math_fix_version", "math_fix_version"),
    )


def _set_values(*, from_values: str, to_values: str) -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.drop_constraint(op.f(VALUE_CHECK), "mf_wsp_verdicts", type_="check")
        op.create_check_constraint(op.f(VALUE_CHECK), "mf_wsp_verdicts", to_values)
        return
    with op.batch_alter_table("mf_wsp_verdicts", copy_from=_mf_wsp_verdicts(from_values)) as batch:
        batch.drop_constraint(op.f(VALUE_CHECK), type_="check")
        batch.create_check_constraint(op.f(VALUE_CHECK), to_values)


def upgrade() -> None:
    _set_values(from_values=OLD_VALUES, to_values=NEW_VALUES)


def downgrade() -> None:
    in_use = (
        op.get_bind()
        .execute(sa.text("SELECT COUNT(*) FROM mf_wsp_verdicts WHERE value = :v"), {"v": NEW_VALUE})
        .scalar_one()
    )
    if in_use:
        raise RuntimeError(
            f"{in_use} WSP verdict(s) read {NEW_VALUE}; the downgrade would make them invalid. "
            "Delete or re-decide them first."
        )
    _set_values(from_values=NEW_VALUES, to_values=OLD_VALUES)
