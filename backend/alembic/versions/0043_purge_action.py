"""The ``purge`` approval action: an agent's permanent delete of one archived run or part
(ENH-014, operator ruling ENH014-PW4-G2G3, 2026-11-30; ``forge_purge``).

Revision ID: 0043_purge_action
Revises: 0042_wsp_editor_wait
Create Date: 2026-11-30

``mf_approvals``' action CHECK widens to admit ``purge``: an agent's ``POST /runs/{id}/purge`` or
``POST /parts/{id}/purge`` waits for the operator under that action (D14: an unrecoverable delete
needs approval), and approving it purges once. Nothing else changes; no row is written.

A new action rather than ``delete``: the approval read's history form is keyed by action, and the
``delete`` branch's result union would grow, which the answer-contract classifier rates breaking;
a branch for a new action is "conditional form added" (additive).

``0031_wsp_endpoint_register``'s pattern, unchanged: PostgreSQL drops and re-creates the CHECK in
place; SQLite rebuilds the table inside ``batch_alter_table`` with ``copy_from`` describing the
table as it stands (SQLAlchemy does not reflect SQLite CHECKs). ``test_migration_0043.py`` pins
both. **The downgrade refuses while any approval uses the new action**, and names the count.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0043_purge_action"
down_revision: str | None = "0042_wsp_editor_wait"
branch_labels: str | None = None
depends_on: str | None = None

#: The action CHECK as 0031 left it, and as this revision widens it.
OLD_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register')"
)
NEW_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge')"
)
NEW_ACTION = "purge"

#: 0028's names, unchanged by 0031: the action CHECK under the model's name, the other three
#: still double-prefixed (0021's naming defect, recorded as debt there).
DOUBLE = "ck_mf_approvals_ck_mf_approvals_"
ACTION_CHECK = "ck_mf_approvals_action_known"

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _mf_approvals(actions: str) -> sa.Table:
    """``mf_approvals`` as it stands at ``0042`` (0021, 0025's ``batch_id``, 0031's action CHECK;
    no revision since touched the table), for ``copy_from``."""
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
    in_use = (
        op.get_bind()
        .execute(sa.text("SELECT COUNT(*) FROM mf_approvals WHERE action = :a"), {"a": NEW_ACTION})
        .scalar_one()
    )
    if in_use:
        raise RuntimeError(
            f"Refusing to downgrade 0043_purge_action: {in_use} approval row(s) use "
            f"{NEW_ACTION}. Narrowing the action CHECK would fail on PostgreSQL and drop them on a "
            "SQLite rebuild; decide or delete them first."
        )
    _set_actions(from_actions=NEW_ACTIONS, to_actions=OLD_ACTIONS)
