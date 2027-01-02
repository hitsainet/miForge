"""Feature 026 (Permanent J-Lens Interventions, "folds"): ``mf_folds``, ``mf_checkpoints.fold_id``
and the ``intervention_fold`` approval action (FR-026.7, .8, .15; FTDD PD-026-8).

Revision ID: 0049_folds
Revises: 0048_watchlist_scores
Create Date: 2026-12-18

* ``mf_folds`` - one row per fold or folded control (FTDD section 4): the gate, profile, lens,
  patch digest, outcome and equivalence status. Written rows are an index over the fold's
  manifest and ``fold_report.json`` (ADR-004; ``reindex`` rebuilds them).
* ``mf_checkpoints.signal_source`` becomes nullable, beside a new ``fold_id``; the CHECK
  ``signal_source_or_fold`` keeps every non-fold row's source required (Q-T3 (a)), and
  ``signal_source_known`` admits NULL.
* ``mf_fold_phase_claims`` - one row per scoring of an equivalence phase; its primary key
  serialises concurrent posts of one phase (026 review 2, finding 9).
* ``mf_approvals``' action CHECK admits ``intervention_fold`` (0043's pattern).

PostgreSQL alters in place; SQLite rebuilds ``mf_checkpoints`` and ``mf_approvals`` inside
``batch_alter_table`` with ``copy_from`` describing each table as it stands at ``0047``
(SQLAlchemy does not reflect SQLite CHECKs). **The downgrade refuses while any fold row, fold
checkpoint or ``intervention_fold`` approval exists**, and names the counts.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0049_folds"
down_revision: str | None = "0048_watchlist_scores"
branch_labels: str | None = None
depends_on: str | None = None

OLD_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge', "
    "'mcp_client_connect')"
)
NEW_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge', "
    "'intervention_fold', 'mcp_client_connect')"
)
NEW_ACTION = "intervention_fold"

DOUBLE = "ck_mf_approvals_ck_mf_approvals_"
ACTION_CHECK = "ck_mf_approvals_action_known"

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
#: 0001's checkpoint JSON column type.
_CK_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")

SOURCES = "('corpus','self-generation','preference-pairs','reward')"
OLD_SOURCE_CHECK = f"signal_source IN {SOURCES}"
NEW_SOURCE_CHECK = f"signal_source IS NULL OR signal_source IN {SOURCES}"
SOURCE_OR_FOLD = "(signal_source IS NOT NULL) OR (fold_id IS NOT NULL)"


def _mf_approvals(actions: str) -> sa.Table:
    """``mf_approvals`` as it stands at ``0047`` (0045's copy; nothing since touched it), for
    ``copy_from``."""
    return sa.Table(
        "mf_approvals",
        sa.MetaData(),
        sa.Column("id", sa.String(40), nullable=False),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("executor_key", sa.String(200), nullable=False),
        sa.Column("summary", _JSON, nullable=False),
        sa.Column("payload", _JSON, nullable=False),
        sa.Column("request_digest", sa.String(64), nullable=False),
        sa.Column("requested_by", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result", _JSON, nullable=True),
        sa.Column("error", _JSON, nullable=True),
        sa.Column("decided_by", sa.String(64), nullable=True),
        sa.Column("reason", sa.String(2000), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("batch_id", sa.String(40), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_mf_approvals"),
        sa.CheckConstraint(
            "status IN ('pending', 'executing', 'executed', 'rejected', 'expired', 'failed')",
            name=f"{DOUBLE}status_known",
        ),
        sa.CheckConstraint(actions, name=ACTION_CHECK),
        sa.CheckConstraint(
            "(status = 'executed') = (result IS NOT NULL)",
            name=f"{DOUBLE}executed_iff_result",
        ),
        sa.CheckConstraint(
            "(status = 'failed') = (error IS NOT NULL)",
            name=f"{DOUBLE}failed_iff_error",
        ),
        sa.Index("ix_mf_approvals_status_created_at", "status", "created_at"),
    )


def _set_actions(*, from_actions: str, to_actions: str) -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.drop_constraint(op.f(ACTION_CHECK), "mf_approvals", type_="check")
        op.create_check_constraint(op.f(ACTION_CHECK), "mf_approvals", to_actions)
        return
    with op.batch_alter_table("mf_approvals", copy_from=_mf_approvals(from_actions)) as batch:
        batch.drop_constraint(op.f(ACTION_CHECK), type_="check")
        batch.create_check_constraint(op.f(ACTION_CHECK), to_actions)


def _mf_checkpoints() -> sa.Table:
    """``mf_checkpoints`` as it stands at ``0047`` (0001, plus 0046's ``math_fix_version``), for
    ``copy_from``."""
    return sa.Table(
        "mf_checkpoints",
        sa.MetaData(),
        sa.Column("name", sa.String(length=512), nullable=False),
        sa.Column("run_id", sa.String(length=64), nullable=False),
        sa.Column("step", sa.Integer(), nullable=False),
        sa.Column("domain", sa.String(length=128), nullable=True),
        sa.Column("domain_state", sa.String(length=16), nullable=False),
        sa.Column("signal_source", sa.String(length=32), nullable=False),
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
        sa.CheckConstraint(
            "(domain_state = 'recorded') = (domain IS NOT NULL)",
            name="ck_mf_checkpoints_domain_value_iff_recorded",
        ),
        sa.CheckConstraint(
            "domain_state IN ('recorded','asserted_null','absent')",
            name="ck_mf_checkpoints_domain_state_is_a_checkpoint_state",
        ),
        sa.CheckConstraint(OLD_SOURCE_CHECK, name="ck_mf_checkpoints_signal_source_known"),
        sa.CheckConstraint("step >= 0", name="ck_mf_checkpoints_step_non_negative"),
        sa.PrimaryKeyConstraint("name", name="pk_mf_checkpoints"),
        sa.Index("ix_mf_checkpoints_domain_state", "domain_state"),
        sa.Index("ix_mf_checkpoints_parent", "parent"),
        sa.Index("ix_mf_checkpoints_run_id_step", "run_id", "step"),
        sa.Index("ix_mf_checkpoints_math_fix_version", "math_fix_version"),
    )


SOURCE_CHECK = "ck_mf_checkpoints_signal_source_known"
OR_FOLD_CHECK = "ck_mf_checkpoints_signal_source_or_fold"


def _create_folds() -> None:
    outcome = "('written','refused','interrupted')"
    op.create_table(
        "mf_folds",
        sa.Column("id", sa.String(64), nullable=False),
        sa.Column("checkpoint_name", sa.String(512), nullable=True),
        sa.Column("base_checkpoint_name", sa.String(512), nullable=False),
        sa.Column("base_weights_sha256", sa.String(64), nullable=False),
        sa.Column("intervention_record_id", sa.String(128), nullable=False),
        sa.Column("profile_id", sa.String(64), nullable=False),
        sa.Column("profile_sha256", sa.String(64), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("gate_decision", sa.String(32), nullable=False),
        sa.Column("gate_record_digest", sa.String(64), nullable=False),
        sa.Column("primitive", sa.String(32), nullable=False),
        sa.Column("layer_scope", sa.JSON(), nullable=False),
        sa.Column("patch_digest", sa.String(64), nullable=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("control_of", sa.String(64), nullable=True),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("refusal_code", sa.String(64), nullable=True),
        sa.Column("equivalence", sa.String(16), nullable=False),
        sa.Column("report_sha256", sa.String(64), nullable=True),
        # D-026-P1: the pack version a pack fold resolved its base through (mf_packs.id).
        sa.Column("pack_id", sa.String(64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(f"outcome IN {outcome}", name=op.f("ck_mf_folds_outcome_known")),
        sa.CheckConstraint("role IN ('fold','control')", name=op.f("ck_mf_folds_role_known")),
        sa.CheckConstraint(
            "equivalence IN ('unproven','proven','failed')",
            name=op.f("ck_mf_folds_equivalence_known"),
        ),
        sa.CheckConstraint("gate_decision = 'go'", name=op.f("ck_mf_folds_gate_is_go")),
        sa.CheckConstraint(
            "(outcome = 'written') = (checkpoint_name IS NOT NULL)",
            name=op.f("ck_mf_folds_written_iff_checkpoint"),
        ),
        sa.CheckConstraint(
            "refusal_code IS NULL OR outcome = 'refused'",
            name=op.f("ck_mf_folds_code_only_when_refused"),
        ),
        sa.CheckConstraint(
            "(role = 'control') = (control_of IS NOT NULL)",
            name=op.f("ck_mf_folds_control_iff_of"),
        ),
        sa.CheckConstraint(
            "equivalence = 'unproven' OR (outcome = 'written' AND role = 'fold')",
            name=op.f("ck_mf_folds_proof_only_when_written"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_mf_folds")),
    )
    op.create_index("ix_mf_folds_base", "mf_folds", ["base_checkpoint_name"])
    op.create_index("ix_mf_folds_control_of", "mf_folds", ["control_of"])
    # Review 2, finding 9: one claim per scoring of a phase (the primary key serialises posts).
    op.create_table(
        "mf_fold_phase_claims",
        sa.Column("fold_id", sa.String(64), nullable=False),
        sa.Column("phase", sa.String(32), nullable=False),
        sa.Column("scoring", sa.Integer(), nullable=False),
        sa.Column(
            "claimed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "fold_id", "phase", "scoring", name=op.f("pk_mf_fold_phase_claims")
        ),
    )


def _checkpoints_up() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.add_column("mf_checkpoints", sa.Column("fold_id", sa.String(64), nullable=True))
        op.alter_column("mf_checkpoints", "signal_source", nullable=True)
        op.drop_constraint(op.f(SOURCE_CHECK), "mf_checkpoints", type_="check")
        op.create_check_constraint(op.f(SOURCE_CHECK), "mf_checkpoints", NEW_SOURCE_CHECK)
        op.create_check_constraint(op.f(OR_FOLD_CHECK), "mf_checkpoints", SOURCE_OR_FOLD)
    else:
        with op.batch_alter_table("mf_checkpoints", copy_from=_mf_checkpoints()) as batch:
            batch.add_column(sa.Column("fold_id", sa.String(64), nullable=True))
            batch.alter_column("signal_source", existing_type=sa.String(32), nullable=True)
            batch.drop_constraint(op.f(SOURCE_CHECK), type_="check")
            batch.create_check_constraint(op.f(SOURCE_CHECK), NEW_SOURCE_CHECK)
            batch.create_check_constraint(op.f(OR_FOLD_CHECK), SOURCE_OR_FOLD)
    op.create_index("ix_mf_checkpoints_fold_id", "mf_checkpoints", ["fold_id"])


def _checkpoints_down() -> None:
    op.drop_index("ix_mf_checkpoints_fold_id", table_name="mf_checkpoints")
    if op.get_bind().dialect.name == "postgresql":
        op.drop_constraint(op.f(OR_FOLD_CHECK), "mf_checkpoints", type_="check")
        op.drop_constraint(op.f(SOURCE_CHECK), "mf_checkpoints", type_="check")
        op.create_check_constraint(op.f(SOURCE_CHECK), "mf_checkpoints", OLD_SOURCE_CHECK)
        op.alter_column("mf_checkpoints", "signal_source", nullable=False)
        op.drop_column("mf_checkpoints", "fold_id")
        return
    current = _mf_checkpoints()
    current.append_column(sa.Column("fold_id", sa.String(64), nullable=True))
    for constraint in list(current.constraints):
        if getattr(constraint, "name", None) == SOURCE_CHECK:
            current.constraints.discard(constraint)
    current.append_constraint(sa.CheckConstraint(NEW_SOURCE_CHECK, name=op.f(SOURCE_CHECK)))
    current.append_constraint(sa.CheckConstraint(SOURCE_OR_FOLD, name=op.f(OR_FOLD_CHECK)))
    with op.batch_alter_table("mf_checkpoints", copy_from=current) as batch:
        batch.drop_constraint(op.f(OR_FOLD_CHECK), type_="check")
        batch.drop_constraint(op.f(SOURCE_CHECK), type_="check")
        batch.create_check_constraint(op.f(SOURCE_CHECK), OLD_SOURCE_CHECK)
        batch.alter_column("signal_source", existing_type=sa.String(32), nullable=False)
        batch.drop_column("fold_id")


def upgrade() -> None:
    _set_actions(from_actions=OLD_ACTIONS, to_actions=NEW_ACTIONS)
    _checkpoints_up()
    _create_folds()


def downgrade() -> None:
    bind = op.get_bind()
    counts = {
        "mf_folds rows": bind.execute(sa.text("SELECT COUNT(*) FROM mf_folds")).scalar_one(),
        "fold checkpoints": bind.execute(
            sa.text("SELECT COUNT(*) FROM mf_checkpoints WHERE fold_id IS NOT NULL")
        ).scalar_one(),
        f"{NEW_ACTION} approvals": bind.execute(
            sa.text("SELECT COUNT(*) FROM mf_approvals WHERE action = :a"), {"a": NEW_ACTION}
        ).scalar_one(),
    }
    in_use = {k: v for k, v in counts.items() if v}
    if in_use:
        raise RuntimeError(
            f"Refusing to downgrade 0049_folds: {in_use}. A fold checkpoint has no signal "
            "source, so narrowing the column would fail; delete the folds and decide or "
            "delete the approvals first."
        )
    op.drop_index("ix_mf_folds_control_of", table_name="mf_folds")
    op.drop_index("ix_mf_folds_base", table_name="mf_folds")
    op.drop_table("mf_fold_phase_claims")
    op.drop_table("mf_folds")
    _checkpoints_down()
    _set_actions(from_actions=NEW_ACTIONS, to_actions=OLD_ACTIONS)
