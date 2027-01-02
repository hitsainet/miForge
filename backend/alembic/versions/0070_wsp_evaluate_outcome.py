"""A requested evaluation's refusal is kept and reported, not dropped (2026-12-28).

Revision ID: 0070_wsp_evaluate_outcome
Revises: 0069_wsp_barrier_kind
Create Date: 2026-12-28

Found live 2026-12-28: candidate ``wspc_4f9798169e85`` was evaluated by the
``wsp-evaluate-requested`` beat after its replay, the evaluation was refused, and the beat had
already deleted its ``mf_wsp_evaluate_requests`` row: the refusal reached only a log line, and the
caller read "no verdict" for ever. The row now stays and says what happened:

* ``state`` - ``waiting`` (the sweep takes it once ``next_attempt_at`` has passed) or ``refused``
  (terminal; never swept again until a new evaluate resets it).
* ``attempts`` - evaluations the sweep has started for this request (counted when it takes the
  row, so a worker killed mid-evaluation is bounded by the cap too).
* ``last_code``, ``last_message``, ``last_attempt_at`` - the last refusal and when it was tried.
* ``next_attempt_at`` - when the sweep may take the row again (a transient refusal's back-off, or
  the claim of an evaluation in flight).

Additive: ``state`` and ``attempts`` are NOT NULL with server defaults (``waiting``, ``0``), so
the rows already queued read as before; the rest are nullable. Neither engine rebuilds a table,
and the downgrade drops the six columns.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0070_wsp_evaluate_outcome"
down_revision: str | None = "0069_wsp_barrier_kind"
branch_labels: str | None = None
depends_on: str | None = None

TABLE = "mf_wsp_evaluate_requests"
COLUMNS = (
    "next_attempt_at",
    "last_attempt_at",
    "last_message",
    "last_code",
    "attempts",
    "state",
)


def upgrade() -> None:
    op.add_column(
        TABLE,
        sa.Column("state", sa.String(16), nullable=False, server_default=sa.text("'waiting'")),
    )
    op.add_column(
        TABLE, sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0"))
    )
    op.add_column(TABLE, sa.Column("last_code", sa.String(128), nullable=True))
    op.add_column(TABLE, sa.Column("last_message", sa.Text(), nullable=True))
    op.add_column(TABLE, sa.Column("last_attempt_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(TABLE, sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    for column in COLUMNS:
        op.drop_column(TABLE, column)
