"""Migration ``0070_wsp_evaluate_outcome`` (2026-12-28): a requested evaluation's refusal
is kept on its ``mf_wsp_evaluate_requests`` row. The upgrade adds ``state`` and ``attempts`` (NOT
NULL, server defaults ``waiting`` and ``0``, so a row queued before reads as waiting with no
attempt) and four nullable columns; the downgrade drops the six and keeps the row; a second upgrade
restores them. Runs on SQLite, and on PostgreSQL when ``MIFORGE_TEST_DATABASE_URL`` names one."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import (
    HEX,
    NOW,
    bundle_row,
    candidate_row,
    config,
    engine_at_head,
    insert,
    run_row,
)

REVISION = "0070_wsp_evaluate_outcome"
BEFORE = "0069_wsp_barrier_kind"
TABLE = "mf_wsp_evaluate_requests"
NEW = {"state", "attempts", "last_code", "last_message", "last_attempt_at", "next_attempt_at"}
CANDIDATE = "wspc_00000000007a"


def _columns(url: str) -> set[str]:
    engine = sa.create_engine(url)
    try:
        with engine.connect() as conn:
            return {c["name"] for c in sa.inspect(conn).get_columns(TABLE)}
    finally:
        engine.dispose()


@pytest.fixture()
def at_0069(tmp_path) -> Iterator[str]:  # type: ignore[no-untyped-def]
    engine = engine_at_head(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    command.downgrade(config(url), BEFORE)
    old = sa.create_engine(url)
    with old.begin() as conn:
        bundle_row(conn)
        run_id = run_row(conn)
        candidate_row(conn, run_id, CANDIDATE)
        # A request queued before the migration: only the 0057 columns exist.
        insert(conn, TABLE, candidate_id=CANDIDATE, request_sha256=HEX, requested_at=NOW)
    old.dispose()
    yield url
    command.upgrade(config(url), "head")


def test_the_upgrade_adds_the_columns_and_an_old_row_reads_waiting(at_0069: str) -> None:
    assert NEW.isdisjoint(_columns(at_0069))
    command.upgrade(config(at_0069), REVISION)
    assert NEW <= _columns(at_0069)
    engine = sa.create_engine(at_0069)
    try:
        with engine.connect() as conn:
            row = conn.execute(
                sa.text(
                    f"SELECT state, attempts, last_code, last_message, last_attempt_at, "
                    f"next_attempt_at FROM {TABLE} WHERE candidate_id = :c"
                ),
                {"c": CANDIDATE},
            ).one()
    finally:
        engine.dispose()
    assert tuple(row) == ("waiting", 0, None, None, None, None)


def test_the_downgrade_drops_the_columns_keeps_the_row_and_the_round_trip_restores(
    at_0069: str,
) -> None:
    command.upgrade(config(at_0069), REVISION)
    engine = sa.create_engine(at_0069)
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                f"UPDATE {TABLE} SET state = 'refused', attempts = 3, "
                "last_code = 'wsp_measure_gpu_busy' WHERE candidate_id = :c"
            ),
            {"c": CANDIDATE},
        )
    engine.dispose()
    command.downgrade(config(at_0069), BEFORE)
    assert NEW.isdisjoint(_columns(at_0069))
    engine = sa.create_engine(at_0069)
    try:
        with engine.connect() as conn:
            kept = conn.execute(sa.text(f"SELECT candidate_id, request_sha256 FROM {TABLE}")).all()
    finally:
        engine.dispose()
    assert [tuple(r) for r in kept] == [(CANDIDATE, HEX)]
    command.upgrade(config(at_0069), REVISION)
    assert NEW <= _columns(at_0069)
