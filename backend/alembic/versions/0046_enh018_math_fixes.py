"""ENH-018 math corrections (feature 028, FTDD section 2): labels and recorded figures.

Revision ID: 0046_enh018_math_fixes
Revises: 0045_mcp_client_approval
Create Date: 2026-12-16

``math_fix_version text null`` on the five tables whose rows carry a computed figure: runs,
checkpoints, adapters, merges and WSP verdicts. Writers stamp ``core.thresholds.MATH_FIX_VERSION``
(IC-5); **null means computed before the corrections** (E1) and is never back-filled, because
nothing can tell after the fact which pre-028 row the corrections would have changed. The re-run
list (``services/rerun_list.py``) reads exactly the null rows.

``mf_merges`` gains the merge's recorded parity figure and the dtype it was taken in (FR-028.23);
``mf_scores`` gains the Wilson bounds of a binary aggregation (FR-028.19). Every column is
nullable, so the upgrade rewrites no data and needs no SQLite table rebuild (a plain ``ADD
COLUMN``); each label column is indexed for the list's null filter. The downgrade drops the
indexes, then the columns (SQLite 3.35+ ``DROP COLUMN``; no constraint names them).
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from alembic import op

revision: str = "0046_enh018_math_fixes"
down_revision: str | None = "0045_mcp_client_approval"
branch_labels: str | None = None
depends_on: str | None = None

#: The five labelled tables (FTDD section 2).
LABELLED = ("mf_runs", "mf_checkpoints", "mf_adapters", "mf_merges", "mf_wsp_verdicts")

#: ``(table, column, type)`` for every column this revision adds, in add order.
COLUMNS: tuple[tuple[str, str, Any], ...] = (
    *((table, "math_fix_version", sa.Text()) for table in LABELLED),
    ("mf_merges", "parity_max_abs_logit_diff", sa.Float()),
    ("mf_merges", "parity_dtype", sa.Text()),
    ("mf_scores", "interval_low", sa.Float()),
    ("mf_scores", "interval_high", sa.Float()),
)


def _index(table: str) -> str:
    """The naming convention's ``ix_<table>_<column>``, as the declarations produce it."""
    return f"ix_{table}_math_fix_version"


def upgrade() -> None:
    for table, column, type_ in COLUMNS:
        op.add_column(table, sa.Column(column, type_, nullable=True))
    # The re-run list's null filter reads this column on every rule (FTDD section 6).
    for table in LABELLED:
        op.create_index(_index(table), table, ["math_fix_version"])


def downgrade() -> None:
    for table in reversed(LABELLED):
        op.drop_index(_index(table), table_name=table)
    for table, column, _type in reversed(COLUMNS):
        op.drop_column(table, column)
