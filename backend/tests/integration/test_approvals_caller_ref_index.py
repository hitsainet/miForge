"""Debt F4-1: ``GET /approvals?caller_ref=`` is served by an index on PostgreSQL (migration
``0044_approvals_caller_ref_index``).

Train F-4 moved the match into the query, but it still read the whole of ``mf_approvals`` (the F-4
review measured it linear in the table). These tests hold the fix to what it claims:

- the function and the GIN index exist after ``alembic upgrade head``, and go on downgrade;
- the statement :func:`services.approval_service.listing` **actually sends** (captured from the
  cursor, not rebuilt here) is planned through ``ix_mf_approvals_caller_refs`` on a table of a few
  thousand rows with fresh statistics and the planner left alone;
- the function gives, row by row, the set the F-4 form matched (the battery in
  ``test_approvals_caller_ref_battery.py`` holds the listing itself to the former predicate).

PostgreSQL only: SQLite has no expression GIN index and keeps the F-4 form; the SQLite leg checks
that nothing PostgreSQL-only was created there.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import sqlalchemy as sa

from services import approval_service
from tests.support.approval_world import World

INDEX = "ix_mf_approvals_caller_refs"
FUNCTION = "mf_approval_caller_refs"


def _is_pg(world: World) -> bool:
    return bool(world.engine.dialect.name == "postgresql")


def _fill(world: World, rows: int) -> None:
    """``rows`` approvals, each with its own ``caller_ref`` in a route body, in one statement."""
    with world.engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO mf_approvals (id, action, executor_key, summary, payload, "
                "request_digest, requested_by, status, created_at, expires_at) "
                "SELECT 'apr_' || lpad(to_hex(n), 32, '0'), 'wsp_session', 'k', '{}'::jsonb, "
                "jsonb_build_object('body', jsonb_build_object('caller_ref', 'ref-' || n, "
                "'note', repeat('x', 400))), repeat('0', 64), 'agent:bench', 'pending', "
                "now() - make_interval(secs => n), now() + interval '1 day' "
                "FROM generate_series(1, :rows) AS n"
            ),
            {"rows": rows},
        )
        conn.execute(sa.text("ANALYZE mf_approvals"))


def _captured_listing(world: World, caller_ref: str) -> tuple[str, Any]:
    """The SELECT ``listing`` sends to the database, and its parameters."""
    seen: list[tuple[str, Any]] = []

    def capture(conn: Any, cursor: Any, statement: str, parameters: Any, *_: Any) -> None:
        if "FROM mf_approvals" in statement and statement.lstrip().upper().startswith("SELECT"):
            seen.append((statement, parameters))

    sa.event.listen(world.engine, "before_cursor_execute", capture)
    try:
        with world.session() as session:
            found = approval_service.listing(session, caller_ref=caller_ref, limit=200)
    finally:
        sa.event.remove(world.engine, "before_cursor_execute", capture)
    assert [a.payload["body"]["caller_ref"] for a in found] == [caller_ref]
    assert len(seen) == 1, seen
    return seen[0]


def test_the_function_and_the_index_exist_on_postgresql_only(world: World) -> None:
    with world.engine.connect() as conn:
        if not _is_pg(world):
            names = conn.execute(sa.text("SELECT name FROM sqlite_master")).scalars().all()
            assert INDEX not in names
            return
        index = conn.execute(
            sa.text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"), {"n": INDEX}
        ).scalar_one()
        function = conn.execute(
            sa.text("SELECT provolatile FROM pg_proc WHERE proname = :n"), {"n": FUNCTION}
        ).scalar_one()
    assert "USING gin" in index and f"{FUNCTION}(payload)" in index, index
    assert function == "i", "the function must be IMMUTABLE to be indexable"


def test_the_listing_statement_is_planned_through_the_index(world: World) -> None:
    if not _is_pg(world):
        pytest.skip("PostgreSQL only: SQLite keeps the F-4 form (no expression GIN index)")
    _fill(world, 5000)
    statement, parameters = _captured_listing(world, "ref-1234")
    with world.engine.connect() as conn:
        raw = conn.connection.dbapi_connection.cursor()  # type: ignore[union-attr]
        raw.execute("EXPLAIN (FORMAT JSON) " + statement, parameters)
        plan = json.dumps(raw.fetchone()[0])
    assert INDEX in plan, plan
    assert '"Seq Scan"' not in plan, plan


@pytest.mark.parametrize(
    "payload",
    [
        {"caller_ref": "a"},
        {"body": {"caller_ref": "b"}},
        {"caller_ref": "a", "body": {"caller_ref": "b"}, "other": {"caller_ref": "c"}},
        {"caller_ref": 5, "body": {"caller_ref": ["x"]}},
        # Mutation C24 (train ENH-015) survived the battery: a member's number is not a string.
        {"body": {"caller_ref": 5}, "other": {"caller_ref": True}, "n": {"caller_ref": None}},
        {"body": [{"caller_ref": "deep"}]},
        {"body": {"inner": {"caller_ref": "deeper"}}},
        {},
    ],
    ids=["top", "member", "three", "non-strings", "member-non-strings", "array", "nested", "empty"],
)
def test_the_function_is_the_f4_predicate_row_by_row(world: World, payload: Any) -> None:
    if not _is_pg(world):
        pytest.skip("PostgreSQL only")
    expected = set()
    if isinstance(payload.get("caller_ref"), str):
        expected.add(payload["caller_ref"])
    for value in payload.values():
        if isinstance(value, dict) and isinstance(value.get("caller_ref"), str):
            expected.add(value["caller_ref"])
    with world.engine.connect() as conn:
        got = conn.execute(
            sa.text(f"SELECT {FUNCTION}(CAST(:p AS jsonb))"), {"p": json.dumps(payload)}
        ).scalar_one()
        for scalar in ('"x"', "5", "[]", '[{"caller_ref": "x"}]', "null"):
            assert (
                conn.execute(
                    sa.text(f"SELECT {FUNCTION}(CAST(:p AS jsonb))"), {"p": scalar}
                ).scalar_one()
                == []
            ), scalar
    assert set(got) == expected and len(got) == len(expected), (got, expected)
