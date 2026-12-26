"""Migration ``0055_wsp_reverdicts`` (016 FTASKS 30.8): ``mf_wsp_reverdicts`` exists and the
approval action CHECK admits ``wsp_reverdict``; the downgrade refuses while a ``wsp_reverdict``
approval exists, then drops the table and narrows the CHECK; the upgrade restores both. Runs on
SQLite and, in CI's PostgreSQL job, on PostgreSQL."""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import config, engine_at_head, insert

BEFORE = "0054_wsp_submissions"


def _approval(conn: sa.Connection, approval_id: str) -> None:
    insert(
        conn,
        "mf_approvals",
        id=approval_id,
        action="wsp_reverdict",
        executor_key="k",
        summary="{}",
        payload="{}",
        request_digest="0" * 64,
        requested_by="agent:t",
        status="pending",
        expires_at="2026-12-19 00:00:00+00:00",
    )


def _has_table(url: str) -> bool:
    engine = sa.create_engine(url)
    try:
        return sa.inspect(engine).has_table("mf_wsp_reverdicts")
    finally:
        engine.dispose()


def test_the_round_trip_refuses_over_a_reverdict_approval(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        _approval(conn, "apr_reverdict_1")
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    assert _has_table(url)
    with pytest.raises(RuntimeError, match="wsp_reverdict approvals"):
        command.downgrade(config(url), BEFORE)
    check = sa.create_engine(url)
    with check.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_approvals WHERE action = 'wsp_reverdict'"))
    check.dispose()
    command.downgrade(config(url), BEFORE)
    assert not _has_table(url)
    down = sa.create_engine(url)
    with pytest.raises(sa.exc.IntegrityError), down.begin() as conn:
        _approval(conn, "apr_reverdict_2")
    down.dispose()
    command.upgrade(config(url), "head")
    assert _has_table(url)
    up = sa.create_engine(url)
    with up.begin() as conn:
        _approval(conn, "apr_reverdict_3")
        conn.execute(sa.text("DELETE FROM mf_approvals WHERE action = 'wsp_reverdict'"))
    up.dispose()
