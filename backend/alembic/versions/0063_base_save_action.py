"""The ``base_save`` approval action (2026-12-25, operator option A).

Revision ID: 0063_base_save_action
Revises: 0062_save_base_jobs
Create Date: 2026-12-25

* ``mf_approvals``' action CHECK admits ``base_save`` (0059's pattern): saving a base model as a
  checkpoint (``POST /checkpoints/save-base``, ``forge_save_base_checkpoint``) uses no card, so it
  now waits for its own action instead of ``gpu_start``. Rows filed as ``gpu_start`` before stay
  as they are, and their stored results still validate (the answers contract keeps the save-base
  result in ``gpu_start``'s history form).
  **The downgrade refuses while any ``base_save`` approval exists.**
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0063_base_save_action"
down_revision: str | None = "0062_save_base_jobs"
branch_labels: str | None = None
depends_on: str | None = None

OLD_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge', "
    "'intervention_fold', 'mcp_client_connect', 'wsp_reverdict', 'reindex')"
)
NEW_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge', "
    "'intervention_fold', 'mcp_client_connect', 'wsp_reverdict', 'reindex', 'base_save')"
)
NEW_ACTION = "base_save"

DOUBLE = "ck_mf_approvals_ck_mf_approvals_"
ACTION_CHECK = "ck_mf_approvals_action_known"

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _mf_approvals(actions: str) -> sa.Table:
    """``mf_approvals`` as it stands at ``0062`` (0059's copy; nothing since touched it), for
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


def upgrade() -> None:
    _set_actions(from_actions=OLD_ACTIONS, to_actions=NEW_ACTIONS)


def downgrade() -> None:
    held = (
        op.get_bind()
        .execute(sa.text("SELECT COUNT(*) FROM mf_approvals WHERE action = :a"), {"a": NEW_ACTION})
        .scalar_one()
    )
    if held:
        raise RuntimeError(
            f"0063_base_save_action cannot be downgraded while {held} {NEW_ACTION} approval(s) "
            "exist; delete them first."
        )
    _set_actions(from_actions=NEW_ACTIONS, to_actions=OLD_ACTIONS)
