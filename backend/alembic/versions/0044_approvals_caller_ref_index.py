"""An index behind ``GET /approvals?caller_ref=`` on PostgreSQL (debt F4-1, train F-4).

Revision ID: 0044_approvals_caller_ref_index
Revises: 0043_purge_action
Create Date: 2026-12-01

Train F-4 moved the ``caller_ref`` match into the query (``services.approval_service.
CALLER_REF_MATCH``), but on PostgreSQL it still read every row of ``mf_approvals``: 48 to 53 ms
at 20,000 rows, linear in the table, and the table has no retention (F-4 review §2.1).

This revision adds, **on PostgreSQL only**:

- ``mf_approval_caller_refs(jsonb) RETURNS text[]``, an ``IMMUTABLE`` SQL function giving
  exactly the set of values the former predicate matched: the payload is an object, and its own
  ``caller_ref`` or the ``caller_ref`` of one of its object members is a JSON **string** (never a
  number, boolean, array or object, never deeper, never inside an array);
- ``ix_mf_approvals_caller_refs``, a GIN index on that expression.

The match becomes ``mf_approval_caller_refs(payload) @> ARRAY[:caller_ref]``, which the index
serves. ``tests/integration/test_approvals_caller_ref_battery.py`` holds it to the former
predicate; ``tests/integration/test_approvals_caller_ref_index.py`` requires the index to exist
and to be chosen. SQLite (the unit suite and Compose development) is unchanged: it has no
expression GIN index, and its form stays the F-4 one.

The model declares the index too (``models/approval.py``, ``ddl_if`` PostgreSQL), so
``test_db_migration.py`` compares it on PostgreSQL; ``test_approvals_caller_ref_index.py``
requires it to exist and to be chosen.
"""

from __future__ import annotations

from alembic import op

revision: str = "0044_approvals_caller_ref_index"
down_revision: str | None = "0043_purge_action"
branch_labels: str | None = None
depends_on: str | None = None

FUNCTION = "mf_approval_caller_refs"
INDEX = "ix_mf_approvals_caller_refs"

#: ``->>`` on a JSON string gives its decoded text, so the array holds exactly what
#: ``payload -> 'caller_ref' = to_jsonb(CAST(:caller_ref AS text))`` compared. ``->`` with a key on
#: an array or a scalar is NULL, whose ``jsonb_typeof`` is NULL, so neither is kept; a top-level
#: ``->`` on a non-object payload is NULL the same way.
CREATE_FUNCTION = f"""
CREATE FUNCTION {FUNCTION}(payload jsonb) RETURNS text[]
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
  SELECT ARRAY(
    SELECT payload ->> 'caller_ref'
     WHERE jsonb_typeof(payload) = 'object'
       AND jsonb_typeof(payload -> 'caller_ref') = 'string'
    UNION
    -- jsonb_each raises on an array or a scalar, hence the CASE (the F-4 form's guard).
    SELECT member.value ->> 'caller_ref'
      FROM jsonb_each(CASE WHEN jsonb_typeof(payload) = 'object' THEN payload
                           ELSE CAST('{{}}' AS jsonb) END) AS member
     WHERE jsonb_typeof(member.value -> 'caller_ref') = 'string'
  )
$$
"""


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute(CREATE_FUNCTION)
    op.execute(f"CREATE INDEX {INDEX} ON mf_approvals USING gin ({FUNCTION}(payload))")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute(f"DROP INDEX IF EXISTS {INDEX}")
    op.execute(f"DROP FUNCTION IF EXISTS {FUNCTION}(jsonb)")
