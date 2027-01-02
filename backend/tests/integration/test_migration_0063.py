"""Migration 0063: the approval action CHECK admits ``base_save`` (operator option A, 2026-12-25);
the downgrade refuses over one. 0059's test, for the new action."""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import HEX, NOW, config, engine_at_head, insert

BEFORE = "0062_save_base_jobs"


def _approval(conn: sa.Connection, approval_id: str, action: str) -> None:
    insert(
        conn,
        "mf_approvals",
        id=approval_id,
        action=action,
        executor_key="x",
        summary="{}",
        payload="{}",
        request_digest=HEX,
        requested_by="agent:t",
        status="pending",
        expires_at=NOW,
        created_at=NOW,
    )


def test_base_save_is_admitted_beside_an_old_gpu_start_row_and_nonsense_refused(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        _approval(conn, "a1", "base_save")
        _approval(conn, "a2", "gpu_start")
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _approval(conn, "a3", "nonsense")
    engine.dispose()


def test_the_downgrade_refuses_over_a_base_save_approval_and_runs_without_one(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    with engine.begin() as conn:
        _approval(conn, "a1", "base_save")
        _approval(conn, "a2", "gpu_start")
    cfg = config(url)
    with pytest.raises(RuntimeError, match="0063_base_save_action"):
        command.downgrade(cfg, BEFORE)
    with engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM mf_approvals WHERE action = 'base_save'")
    command.downgrade(cfg, BEFORE)
    with engine.begin() as conn:
        held = conn.exec_driver_sql("SELECT action FROM mf_approvals").scalars().all()
    assert held == ["gpu_start"]
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _approval(conn, "b1", "base_save")
    command.upgrade(cfg, "head")
    engine.dispose()
