"""MCP client approval (feature 023; suite ENH-015, BRD-SUITE-MCPAUTH-001; contract
``mistudio.mcp-client-approval/v1``).

Revision ID: 0045_mcp_client_approval
Revises: 0044_approvals_caller_ref_index
Create Date: 2026-12-01

Six tables on feature 023's own metadata (``services/mcp_auth/tables.py``): the registered clients,
the authorization requests, the one-time codes, the issued tokens (SHA-256 digests only, never a
token), the legacy-token use counts and the one-row state that says when counting began. And
``mf_approvals``' action CHECK widens to admit ``mcp_client_connect`` (``0043``'s pattern:
PostgreSQL swaps the CHECK in place; SQLite rebuilds inside ``batch_alter_table`` with
``copy_from``). **The downgrade refuses while any approval uses the new action**, and names the
count.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0045_mcp_client_approval"
down_revision: str | None = "0044_approvals_caller_ref_index"
branch_labels: str | None = None
depends_on: str | None = None

OLD_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge')"
)
NEW_ACTIONS = (
    "action IN ('gpu_start', 'hotupdate_attach', 'delete', 'config_write', "
    "'wsp_session', 'wsp_session_external', 'wsp_endpoint_register', 'purge', "
    "'mcp_client_connect')"
)
NEW_ACTION = "mcp_client_connect"

DOUBLE = "ck_mf_approvals_ck_mf_approvals_"
ACTION_CHECK = "ck_mf_approvals_action_known"

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _mf_approvals(actions: str) -> sa.Table:
    """``mf_approvals`` as it stands at ``0044`` (0043's pattern; ``0044`` added a PostgreSQL-only
    expression index, which SQLite never had), for ``copy_from``."""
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


AWARE = sa.DateTime(timezone=True)


def _create_tables() -> None:
    op.create_table(
        "mf_mcp_clients",
        sa.Column("id", sa.String(40), nullable=False),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("client_name", sa.String(200), nullable=False),
        sa.Column("redirect_uris", _JSON, nullable=False),
        sa.Column("registered_at", AWARE, nullable=False),
        sa.Column("registered_from", sa.String(100), nullable=False),
        sa.Column("user_agent", sa.String(500), nullable=True),
        sa.Column("approved_at", AWARE, nullable=True),
        sa.Column("approved_by", sa.String(64), nullable=True),
        sa.Column("approval_id", sa.String(40), nullable=True),
        sa.Column("resource", sa.String(300), nullable=True),
        sa.Column("last_used_at", AWARE, nullable=True),
        sa.Column("last_source", sa.String(100), nullable=True),
        sa.Column("last_user_agent", sa.String(500), nullable=True),
        sa.Column("revoked_at", AWARE, nullable=True),
        sa.Column("revoked_by", sa.String(64), nullable=True),
        sa.Column("revoked_reason", sa.String(32), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_mf_mcp_clients"),
        sa.CheckConstraint("kind IN ('oauth', 'key')", name="ck_mf_mcp_clients_kind_known"),
        sa.CheckConstraint(
            "revoked_reason IS NULL OR revoked_reason IN ('operator', 'refresh_token_reuse', "
            "'authorization_code_reuse')",
            name="ck_mf_mcp_clients_revoked_reason_known",
        ),
    )
    op.create_index(
        "ix_mf_mcp_clients_registered_from_registered_at",
        "mf_mcp_clients",
        ["registered_from", "registered_at"],
    )
    op.create_table(
        "mf_mcp_auth_requests",
        sa.Column("id", sa.String(40), nullable=False),
        sa.Column("client_id", sa.String(40), nullable=False),
        sa.Column("redirect_uri", sa.String(2000), nullable=False),
        sa.Column("code_challenge", sa.String(128), nullable=False),
        sa.Column("state", sa.String(500), nullable=False),
        sa.Column("origin", sa.String(300), nullable=False),
        sa.Column("resource", sa.String(300), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("source", sa.String(100), nullable=False),
        sa.Column("user_agent", sa.String(500), nullable=True),
        sa.Column("handle_hash", sa.String(64), nullable=False),
        sa.Column("approval_id", sa.String(40), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", AWARE, nullable=False),
        sa.Column("expires_at", AWARE, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_mf_mcp_auth_requests"),
        sa.ForeignKeyConstraint(
            ["client_id"],
            ["mf_mcp_clients.id"],
            name="fk_mf_mcp_auth_requests_client_id_mf_mcp_clients",
        ),
        sa.UniqueConstraint("handle_hash", name="uq_mf_mcp_auth_requests_handle_hash"),
        sa.CheckConstraint(
            "status IN ('pending', 'approved', 'denied', 'expired', 'completed')",
            name="ck_mf_mcp_auth_requests_status_known",
        ),
    )
    op.create_index(
        "ix_mf_mcp_auth_requests_source_created_at",
        "mf_mcp_auth_requests",
        ["source", "created_at"],
    )
    op.create_index("ix_mf_mcp_auth_requests_approval_id", "mf_mcp_auth_requests", ["approval_id"])
    op.create_table(
        "mf_mcp_codes",
        sa.Column("code_hash", sa.String(64), nullable=False),
        sa.Column("request_id", sa.String(40), nullable=False),
        sa.Column("client_id", sa.String(40), nullable=False),
        sa.Column("redirect_uri", sa.String(2000), nullable=False),
        sa.Column("code_challenge", sa.String(128), nullable=False),
        sa.Column("resource", sa.String(300), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("expires_at", AWARE, nullable=False),
        sa.Column("used_at", AWARE, nullable=True),
        sa.PrimaryKeyConstraint("code_hash", name="pk_mf_mcp_codes"),
        sa.ForeignKeyConstraint(
            ["request_id"],
            ["mf_mcp_auth_requests.id"],
            name="fk_mf_mcp_codes_request_id_mf_mcp_auth_requests",
        ),
        sa.ForeignKeyConstraint(
            ["client_id"], ["mf_mcp_clients.id"], name="fk_mf_mcp_codes_client_id_mf_mcp_clients"
        ),
    )
    op.create_index("ix_mf_mcp_codes_request_id", "mf_mcp_codes", ["request_id"])
    op.create_table(
        "mf_mcp_tokens",
        sa.Column("id", sa.String(40), nullable=False),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("client_id", sa.String(40), nullable=False),
        sa.Column("grant_id", sa.String(40), nullable=False),
        sa.Column("access_hash", sa.String(64), nullable=False),
        sa.Column("refresh_hash", sa.String(64), nullable=True),
        sa.Column("code_hash", sa.String(64), nullable=True),
        sa.Column("resource", sa.String(300), nullable=True),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("issued_at", AWARE, nullable=False),
        sa.Column("access_expires_at", AWARE, nullable=True),
        sa.Column("refresh_expires_at", AWARE, nullable=True),
        sa.Column("rotated_from", sa.String(40), nullable=True),
        sa.Column("rotated_at", AWARE, nullable=True),
        sa.Column("revoked_at", AWARE, nullable=True),
        sa.Column("last_used_at", AWARE, nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_mf_mcp_tokens"),
        sa.ForeignKeyConstraint(
            ["client_id"], ["mf_mcp_clients.id"], name="fk_mf_mcp_tokens_client_id_mf_mcp_clients"
        ),
        sa.UniqueConstraint("access_hash", name="uq_mf_mcp_tokens_access_hash"),
        sa.UniqueConstraint("refresh_hash", name="uq_mf_mcp_tokens_refresh_hash"),
        sa.CheckConstraint("kind IN ('oauth', 'key')", name="ck_mf_mcp_tokens_kind_known"),
    )
    op.create_index("ix_mf_mcp_tokens_client_id", "mf_mcp_tokens", ["client_id"])
    op.create_index("ix_mf_mcp_tokens_grant_id", "mf_mcp_tokens", ["grant_id"])
    op.create_table(
        "mf_mcp_auth_state",
        sa.Column("id", sa.Integer, nullable=False, autoincrement=False),
        sa.Column("legacy_counting_since", AWARE, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_mf_mcp_auth_state"),
    )
    op.create_table(
        "mf_mcp_legacy_token_uses",
        sa.Column("source", sa.String(100), nullable=False),
        sa.Column("user_agent", sa.String(500), nullable=False),
        sa.Column("count", sa.BigInteger, nullable=False),
        sa.Column("first_used_at", AWARE, nullable=False),
        sa.Column("last_used_at", AWARE, nullable=False),
        sa.PrimaryKeyConstraint("source", "user_agent", name="pk_mf_mcp_legacy_token_uses"),
    )
    op.execute(
        "INSERT INTO mf_mcp_auth_state (id, legacy_counting_since) VALUES (1, CURRENT_TIMESTAMP)"
    )


def upgrade() -> None:
    _set_actions(from_actions=OLD_ACTIONS, to_actions=NEW_ACTIONS)
    _create_tables()


def downgrade() -> None:
    in_use = (
        op.get_bind()
        .execute(sa.text("SELECT COUNT(*) FROM mf_approvals WHERE action = :a"), {"a": NEW_ACTION})
        .scalar_one()
    )
    if in_use:
        raise RuntimeError(
            f"Refusing to downgrade 0045_mcp_client_approval: {in_use} approval row(s) use "
            f"{NEW_ACTION}. Narrowing the action CHECK would fail on PostgreSQL and drop them on a "
            "SQLite rebuild; decide or delete them first."
        )
    for table in (
        "mf_mcp_legacy_token_uses",
        "mf_mcp_auth_state",
        "mf_mcp_tokens",
        "mf_mcp_codes",
        "mf_mcp_auth_requests",
        "mf_mcp_clients",
    ):
        op.drop_table(table)
    _set_actions(from_actions=NEW_ACTIONS, to_actions=OLD_ACTIONS)
