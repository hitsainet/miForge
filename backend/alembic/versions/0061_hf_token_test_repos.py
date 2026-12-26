"""The operator's list of Hub repositories an agent may test the saved token against.

Revision ID: 0061_hf_token_test_repos
Revises: 0060_secret_settings
Create Date: 2026-12-24

``mf_hf_token_test_repos``: one row per repository (``org/name``) the operator named on the
Settings page. An agent's token test may name only these, or a repository an approved request
named (operator decision 2026-12-24). Additive: a new table on both engines; the downgrade drops
it, and an agent's test then has only the approved requests' repositories.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0061_hf_token_test_repos"
down_revision: str | None = "0060_secret_settings"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_table(
        "mf_hf_token_test_repos",
        sa.Column("repo", sa.String(200), nullable=False),
        sa.Column("added_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("added_by", sa.String(64), nullable=False),
        sa.PrimaryKeyConstraint("repo", name="pk_mf_hf_token_test_repos"),
    )


def downgrade() -> None:
    op.drop_table("mf_hf_token_test_repos")
