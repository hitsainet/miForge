"""WSP A2 (D32, D33; 016 FTASKS 30.5, 30.6): the held-out reuse count per experiment, and the
``mixed`` verdict value.

Revision ID: 0051_wsp_a2_controls
Revises: 0050_wsp_jlens_kinds
Create Date: 2026-12-18

Numbered 0051 at the A2 integration (2026-12-18). Batch 2026-12-19 made one linear chain in merge
order: 0048 (027 watchlist scores), 0049 (026 folds), 0050 (025 WSP J-Lens kinds), then this file,
re-parented onto 0050 (it was 0047 on the A2 branch).

* ``mf_wsp_heldout_uses`` gains ``experiment`` (``String(128)``, not null, default ``''``), and the
  primary key becomes (owner, set_name, row_ids_sha256, experiment): D32 counts a set's reuse per
  (set, experiment). Every existing row is the experiment ``''`` (runs filed without a
  ``caller_ref`` count as one experiment), so no count is lost; the call cap (PF-46) sums every
  experiment's rows.
* ``mf_wsp_verdicts``' ``value_known`` CHECK widens to admit ``mixed`` (D33). The column stays
  ``String(16)``: ``mixed:<guard>`` is rendered from the document's ``mixed_guards``, never stored.

PostgreSQL alters in place; SQLite rebuilds both tables inside ``batch_alter_table`` with
``copy_from`` describing each as it stands (0043's pattern: SQLAlchemy does not reflect SQLite
CHECKs). **The downgrade refuses** while a verdict reads ``mixed`` or a set has a use counted under
a non-empty experiment, and names the count: narrowing would lose them.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0051_wsp_a2_controls"
down_revision: str | None = "0050_wsp_jlens_kinds"
branch_labels: str | None = None
depends_on: str | None = None

OLD_VALUES = "value IN ('improved', 'not_significant', 'regressed', 'no_change', 'unmeasured')"
NEW_VALUES = (
    "value IN ('improved', 'not_significant', 'regressed', 'no_change', 'unmeasured', 'mixed')"
)
VALUE_CHECK = "ck_mf_wsp_verdicts_value_known"
USES_PK = "pk_mf_wsp_heldout_uses"
USES_CHECK = "ck_mf_wsp_heldout_uses_heldout_uses_non_negative"
OLD_KEY = ("owner", "set_name", "row_ids_sha256")
NEW_KEY = (*OLD_KEY, "experiment")

_JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _sqlite() -> bool:
    return bool(op.get_bind().dialect.name == "sqlite")


def _verdicts(values: str) -> sa.Table:
    """``mf_wsp_verdicts`` as it stands at ``0047`` (0028, 0046's ``math_fix_version`` and its
    index), for ``copy_from``."""
    return sa.Table(
        "mf_wsp_verdicts",
        sa.MetaData(),
        sa.Column("verdict_id", sa.String(40), nullable=False),
        sa.Column("candidate_id", sa.String(17), nullable=False),
        sa.Column("request_sha256", sa.String(64), nullable=False),
        sa.Column("value", sa.String(16), nullable=False),
        sa.Column("document", _JSON, nullable=False),
        sa.Column("snapshot", sa.LargeBinary(), nullable=False),
        sa.Column("run_sha256", sa.String(64), nullable=False),
        sa.Column("scorer_owner", sa.String(64), nullable=False),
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


def _uses(with_experiment: bool) -> sa.Table:
    """``mf_wsp_heldout_uses`` as 0028 made it (no revision since touched it), with or without
    ``experiment``, for ``copy_from``."""
    columns = [
        sa.Column("owner", sa.String(64), nullable=False),
        sa.Column("set_name", sa.String(64), nullable=False),
        sa.Column("row_ids_sha256", sa.String(64), nullable=False),
    ]
    if with_experiment:
        columns.append(sa.Column("experiment", sa.String(128), nullable=False, server_default=""))
    return sa.Table(
        "mf_wsp_heldout_uses",
        sa.MetaData(),
        *columns,
        sa.Column("heldout_uses", sa.Integer(), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_candidate_id", sa.String(17), nullable=True),
        sa.CheckConstraint("heldout_uses >= 0", name=USES_CHECK),
        sa.PrimaryKeyConstraint(*(NEW_KEY if with_experiment else OLD_KEY), name=USES_PK),
    )


def _set_values(*, from_values: str, to_values: str) -> None:
    if not _sqlite():
        op.drop_constraint(op.f(VALUE_CHECK), "mf_wsp_verdicts", type_="check")
        op.create_check_constraint(op.f(VALUE_CHECK), "mf_wsp_verdicts", to_values)
        return
    with op.batch_alter_table(
        "mf_wsp_verdicts", copy_from=_verdicts(from_values), recreate="always"
    ) as batch:
        batch.drop_constraint(op.f(VALUE_CHECK), type_="check")
        batch.create_check_constraint(op.f(VALUE_CHECK), to_values)


def upgrade() -> None:
    _set_values(from_values=OLD_VALUES, to_values=NEW_VALUES)
    if not _sqlite():
        op.add_column(
            "mf_wsp_heldout_uses",
            sa.Column("experiment", sa.String(128), nullable=False, server_default=""),
        )
        op.drop_constraint(op.f(USES_PK), "mf_wsp_heldout_uses", type_="primary")
        op.create_primary_key(op.f(USES_PK), "mf_wsp_heldout_uses", list(NEW_KEY))
        return
    with op.batch_alter_table(
        "mf_wsp_heldout_uses", copy_from=_uses(False), recreate="always"
    ) as batch:
        batch.add_column(sa.Column("experiment", sa.String(128), nullable=False, server_default=""))
        batch.drop_constraint(op.f(USES_PK), type_="primary")
        batch.create_primary_key(op.f(USES_PK), list(NEW_KEY))


def downgrade() -> None:
    bind = op.get_bind()
    mixed = bind.execute(
        sa.text("SELECT COUNT(*) FROM mf_wsp_verdicts WHERE value = 'mixed'")
    ).scalar_one()
    named = bind.execute(
        sa.text("SELECT COUNT(*) FROM mf_wsp_heldout_uses WHERE experiment <> ''")
    ).scalar_one()
    if mixed or named:
        raise RuntimeError(
            f"0051_wsp_a2_controls cannot be downgraded: {mixed} verdict(s) read 'mixed' and "
            f"{named} held-out use row(s) name an experiment; narrowing would lose them."
        )
    if not _sqlite():
        op.drop_constraint(op.f(USES_PK), "mf_wsp_heldout_uses", type_="primary")
        op.create_primary_key(op.f(USES_PK), "mf_wsp_heldout_uses", list(OLD_KEY))
        op.drop_column("mf_wsp_heldout_uses", "experiment")
    else:
        with op.batch_alter_table(
            "mf_wsp_heldout_uses", copy_from=_uses(True), recreate="always"
        ) as batch:
            batch.drop_constraint(op.f(USES_PK), type_="primary")
            batch.create_primary_key(op.f(USES_PK), list(OLD_KEY))
            batch.drop_column("experiment")
    _set_values(from_values=NEW_VALUES, to_values=OLD_VALUES)
