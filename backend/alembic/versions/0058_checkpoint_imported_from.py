"""A saved base as a checkpoint (miForge 024 11.2, option A): ``mf_checkpoints.imported_from``.

A base model saved as a miForge checkpoint ran no training step, so like a fold it has no signal
source. The CHECK ``signal_source_or_fold`` widens to also admit a row whose ``imported_from`` is
set; every other row's source stays required.

PostgreSQL alters in place. SQLite rebuilds ``mf_checkpoints`` inside ``batch_alter_table`` with
``copy_from`` describing the table as it stands at ``0057`` IN FULL, indexes included: SQLAlchemy
does not reflect SQLite CHECK constraints, so a reflecting rebuild would drop them in silence.

The downgrade REFUSES while a saved base is indexed: narrowing the CHECK under such a row would
fail, and deleting the row would forget a checkpoint that exists on disk. Remove the saved bases
(or reindex after deleting their directories) first.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0058_checkpoint_imported_from"
down_revision: str | None = "0057_wsp_evaluate_requested"
branch_labels = None
depends_on = None

_CK_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
SOURCES = "('corpus','self-generation','preference-pairs','reward')"
SOURCE_CHECK = "ck_mf_checkpoints_signal_source_known"
SOURCE_CHECK_SQL = f"signal_source IS NULL OR signal_source IN {SOURCES}"
OR_FOLD_CHECK = "ck_mf_checkpoints_signal_source_or_fold"
OLD_OR_FOLD = "(signal_source IS NOT NULL) OR (fold_id IS NOT NULL)"
NEW_OR_FOLD = "(signal_source IS NOT NULL) OR (fold_id IS NOT NULL) OR (imported_from IS NOT NULL)"


def _mf_checkpoints(or_fold: str, *, with_import: bool) -> sa.Table:
    """``mf_checkpoints`` as it stands at ``0057`` (0049's shape), for ``copy_from``."""
    columns: list[sa.Column] = [
        sa.Column("name", sa.String(length=512), nullable=False),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("step", sa.Integer(), nullable=False),
        sa.Column("domain", sa.String(length=128), nullable=True),
        sa.Column("domain_state", sa.String(length=16), nullable=False),
        sa.Column("signal_source", sa.String(length=32), nullable=True),
        sa.Column("parent", sa.String(length=512), nullable=True),
        sa.Column("base_model", sa.String(length=512), nullable=False),
        sa.Column("merged_adapter", _CK_JSON, nullable=True),
        sa.Column("weights_sha256", sa.String(length=64), nullable=False),
        sa.Column("manifest_sha256", sa.String(length=64), nullable=False),
        sa.Column("selector_hash", sa.String(length=64), nullable=True),
        sa.Column("grader_hash", sa.String(length=64), nullable=True),
        sa.Column("optimizer", _CK_JSON, nullable=True),
        sa.Column("test", _CK_JSON, nullable=True),
        sa.Column("retention", _CK_JSON, nullable=True),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "indexed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column("math_fix_version", sa.Text(), nullable=True),
        sa.Column("fold_id", sa.String(64), nullable=True),
    ]
    if with_import:
        columns.append(sa.Column("imported_from", _CK_JSON, nullable=True))
    return sa.Table(
        "mf_checkpoints",
        sa.MetaData(),
        *columns,
        sa.CheckConstraint(
            "(domain_state = 'recorded') = (domain IS NOT NULL)",
            name="ck_mf_checkpoints_domain_value_iff_recorded",
        ),
        sa.CheckConstraint(
            "domain_state IN ('recorded','asserted_null','absent')",
            name="ck_mf_checkpoints_domain_state_is_a_checkpoint_state",
        ),
        sa.CheckConstraint(SOURCE_CHECK_SQL, name=SOURCE_CHECK),
        sa.CheckConstraint(or_fold, name=OR_FOLD_CHECK),
        sa.CheckConstraint("step >= 0", name="ck_mf_checkpoints_step_non_negative"),
        sa.PrimaryKeyConstraint("name", name="pk_mf_checkpoints"),
        sa.Index("ix_mf_checkpoints_domain_state", "domain_state"),
        sa.Index("ix_mf_checkpoints_parent", "parent"),
        sa.Index("ix_mf_checkpoints_run_id_step", "run_id", "step"),
        sa.Index("ix_mf_checkpoints_math_fix_version", "math_fix_version"),
        sa.Index("ix_mf_checkpoints_fold_id", "fold_id"),
    )


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.add_column("mf_checkpoints", sa.Column("imported_from", _CK_JSON, nullable=True))
        op.drop_constraint(op.f(OR_FOLD_CHECK), "mf_checkpoints", type_="check")
        op.create_check_constraint(op.f(OR_FOLD_CHECK), "mf_checkpoints", NEW_OR_FOLD)
        return
    with op.batch_alter_table(
        "mf_checkpoints", copy_from=_mf_checkpoints(OLD_OR_FOLD, with_import=False)
    ) as batch:
        batch.add_column(sa.Column("imported_from", _CK_JSON, nullable=True))
        batch.drop_constraint(op.f(OR_FOLD_CHECK), type_="check")
        batch.create_check_constraint(op.f(OR_FOLD_CHECK), NEW_OR_FOLD)


def downgrade() -> None:
    held = (
        op.get_bind()
        .execute(sa.text("SELECT COUNT(*) FROM mf_checkpoints WHERE imported_from IS NOT NULL"))
        .scalar()
    )
    if held:
        raise RuntimeError(
            f"checkpoint_downgrade_refused: {held} saved base(s) are indexed. Narrowing the "
            "signal-source CHECK under them would fail and deleting them would forget checkpoints "
            "that exist on disk. Remove the saved-base directories and reindex first."
        )
    if op.get_bind().dialect.name == "postgresql":
        op.drop_constraint(op.f(OR_FOLD_CHECK), "mf_checkpoints", type_="check")
        op.create_check_constraint(op.f(OR_FOLD_CHECK), "mf_checkpoints", OLD_OR_FOLD)
        op.drop_column("mf_checkpoints", "imported_from")
        return
    with op.batch_alter_table(
        "mf_checkpoints", copy_from=_mf_checkpoints(NEW_OR_FOLD, with_import=True)
    ) as batch:
        batch.drop_constraint(op.f(OR_FOLD_CHECK), type_="check")
        batch.create_check_constraint(op.f(OR_FOLD_CHECK), OLD_OR_FOLD)
        batch.drop_column("imported_from")
