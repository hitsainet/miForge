"""Migration ``0054_wsp_submissions`` (016 FR-016.56; FTASKS 31.5): ``mf_wsp_submissions`` exists,
``mf_wsp_runs.stop_reason`` admits ``abstained`` and still refuses others, the SQLite rebuild keeps
every row, index and foreign key of ``mf_wsp_runs``, and the downgrade narrows it back but refuses
while a run reads ``abstained``."""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import NOW, bundle_row, config, engine_at_head, insert, run_row

BEFORE = "0053_wsp_verdict_out_of_scope"


def _indexes(conn: sa.Connection) -> set[str]:
    # PostgreSQL too (the CI job runs this file there): ``sqlite_master`` exists only on SQLite.
    if conn.dialect.name == "postgresql":
        rows = conn.execute(
            sa.text("SELECT indexdef FROM pg_indexes WHERE tablename = 'mf_wsp_runs'")
        )
        return {str(r[0]) for r in rows}
    rows = conn.execute(
        sa.text("SELECT sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'mf_wsp_runs'")
    )
    return {str(r[0]) for r in rows if r[0] is not None}


def test_abstained_is_admitted_and_others_still_refused(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        bundle_row(conn)
        run_row(conn, status="completed", outcome="no_change", stop_reason="abstained")
        insert(
            conn,
            "mf_wsp_submissions",
            run_id="wsp_000000000001",
            candidate_order=1,
            kind="submit",
            changed_entries=1,
            admissible=False,
            editor_pick=True,
            kept=False,
            created_at=NOW,
        )
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        run_row(
            conn, "wsp_000000000002", status="completed", outcome="no_change", stop_reason="gave_up"
        )
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        insert(
            conn,
            "mf_wsp_submissions",
            run_id="wsp_000000000009",  # no such run: the foreign key holds after the rebuild
            candidate_order=1,
            kind="submit",
            changed_entries=1,
            admissible=False,
            editor_pick=False,
            kept=False,
            created_at=NOW,
        )
    engine.dispose()


def test_the_round_trip_keeps_rows_and_indexes_and_refuses_while_abstained(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        bundle_row(conn)
        run_row(conn, status="completed", outcome="no_change", stop_reason="submitted")
        run_row(
            conn,
            "wsp_000000000002",
            status="completed",
            outcome="no_change",
            stop_reason="abstained",
        )
        at_head = _indexes(conn)
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    with pytest.raises(RuntimeError, match="abstained"):
        command.downgrade(config(url), BEFORE)
    check = sa.create_engine(url)
    with check.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_wsp_runs WHERE stop_reason = 'abstained'"))
    check.dispose()
    command.downgrade(config(url), BEFORE)
    down = sa.create_engine(url)
    with down.begin() as conn:
        assert _indexes(conn) == at_head
        assert conn.execute(sa.text("SELECT COUNT(*) FROM mf_wsp_runs")).scalar_one() == 1
    with pytest.raises(sa.exc.IntegrityError), down.begin() as conn:
        run_row(
            conn,
            "wsp_000000000003",
            status="completed",
            outcome="no_change",
            stop_reason="abstained",
        )
    down.dispose()
    command.upgrade(config(url), "head")
    up = sa.create_engine(url)
    with up.begin() as conn:
        assert _indexes(conn) == at_head
        run_row(
            conn,
            "wsp_000000000004",
            status="completed",
            outcome="no_change",
            stop_reason="abstained",
        )
        assert conn.execute(sa.text("SELECT COUNT(*) FROM mf_wsp_runs")).scalar_one() == 2
    up.dispose()
