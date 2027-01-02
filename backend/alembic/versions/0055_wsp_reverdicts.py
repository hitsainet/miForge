"""WSP re-verdicts and the ``wsp_reverdict`` approval action (016 FTASKS 30.8; operator
2026-12-20).

Revision ID: 0055_wsp_reverdicts
Revises: 0054_wsp_submissions
Create Date: 2026-12-20

* ``mf_wsp_reverdicts`` - one row per re-issued verdict: a stored verdict's readings concluded
  again under the decision rules of the day, naming the verdict it re-reads (``verdict_id``) and
  the record it supersedes (``supersedes``: the previous re-verdict, or the verdict itself).
  Append-only: a re-verdict never changes ``mf_wsp_verdicts`` and is never updated.
* ``mf_approvals``' action CHECK admits ``wsp_reverdict`` (0049's pattern): an agent's
  re-verdict that moves a recorded value waits for the operator.
  **The downgrade refuses while any re-verdict or ``wsp_reverdict`` approval exists.**
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0055_wsp_reverdicts"
down_revision: str | None = "0054_wsp_submissions"
branch_labels: str | None = None
depends_on: str | None = None

TABLE = "mf_wsp_reverdicts"
OLD_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge', "
    "'intervention_fold', 'mcp_client_connect')"
)
NEW_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge', "
    "'intervention_fold', 'mcp_client_connect', 'wsp_reverdict')"
)
NEW_ACTION = "wsp_reverdict"

DOUBLE = "ck_mf_approvals_ck_mf_approvals_"
ACTION_CHECK = "ck_mf_approvals_action_known"

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _mf_approvals(actions: str) -> sa.Table:
    """``mf_approvals`` as it stands at ``0054`` (0049's copy; nothing since touched it), for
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
    op.create_table(
        "mf_wsp_reverdicts",
        sa.Column("reverdict_id", sa.String(length=40), nullable=False),
        sa.Column("verdict_id", sa.String(length=40), nullable=False),
        sa.Column("supersedes", sa.String(length=40), nullable=False),
        sa.Column("run_id", sa.String(length=16), nullable=False),
        sa.Column("value", sa.String(length=16), nullable=False),
        sa.Column("previous_value", sa.String(length=16), nullable=False),
        sa.Column("document", _JSON, nullable=False),
        sa.Column("requested_by", sa.String(length=64), nullable=False),
        sa.Column("approval_id", sa.String(length=40), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["verdict_id"],
            ["mf_wsp_verdicts.verdict_id"],
            name=op.f("fk_mf_wsp_reverdicts_verdict_id_mf_wsp_verdicts"),
        ),
        sa.PrimaryKeyConstraint("reverdict_id", name=op.f("pk_mf_wsp_reverdicts")),
    )
    op.create_index(op.f("ix_mf_wsp_reverdicts_verdict_id"), TABLE, ["verdict_id"])
    op.create_index(op.f("ix_mf_wsp_reverdicts_run_id"), TABLE, ["run_id"])
    _set_actions(from_actions=OLD_ACTIONS, to_actions=NEW_ACTIONS)


def downgrade() -> None:
    bind = op.get_bind()
    counts = {
        "re-verdicts": bind.execute(sa.text(f"SELECT COUNT(*) FROM {TABLE}")).scalar_one(),
        f"{NEW_ACTION} approvals": bind.execute(
            sa.text("SELECT COUNT(*) FROM mf_approvals WHERE action = :a"), {"a": NEW_ACTION}
        ).scalar_one(),
    }
    held = {k: v for k, v in counts.items() if v}
    if held:
        raise RuntimeError(
            f"0055_wsp_reverdicts cannot be downgraded while records exist: {held}; "
            "delete them first."
        )
    _set_actions(from_actions=NEW_ACTIONS, to_actions=OLD_ACTIONS)
    op.drop_index(op.f("ix_mf_wsp_reverdicts_run_id"), table_name=TABLE)
    op.drop_index(op.f("ix_mf_wsp_reverdicts_verdict_id"), table_name=TABLE)
    op.drop_table(TABLE)
