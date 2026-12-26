"""Encrypted operator secrets: ``mf_secret_settings`` (the Hugging Face token setting).

Revision ID: 0060_secret_settings
Revises: 0059_reindex_action
Create Date: 2026-12-24

One row per stored secret (today only ``hf_token``). ``envelope`` is ``core.secret_box``'s
AES-256-GCM envelope, never plaintext; ``masked`` is the form a read serves. Additive: a new
table on both engines; the downgrade drops it (and with it any stored token, which the operator
then re-enters).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0060_secret_settings"
down_revision: str | None = "0059_reindex_action"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_table(
        "mf_secret_settings",
        sa.Column("key", sa.String(64), nullable=False),
        sa.Column("envelope", sa.Text(), nullable=False),
        sa.Column("masked", sa.String(32), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_by", sa.String(64), nullable=False),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("verified_user", sa.String(128), nullable=True),
        sa.Column("last_check_error", sa.String(32), nullable=True),
        sa.PrimaryKeyConstraint("key", name="pk_mf_secret_settings"),
    )


def downgrade() -> None:
    op.drop_table("mf_secret_settings")
