"""Migration 0048 (027): mf_watchlist_scores exists and mf_runs.stop_reason admits
watchlist_limit, on the schema ``alembic upgrade head`` builds, not the metadata. Without the
CHECK's widening a run stopped by the condition could never be recorded (it would fail at the
terminal write, hours into the run)."""

from __future__ import annotations

import pytest
import sqlalchemy as sa

from tests.support.db import migrated_engine
from tests.support.jobs import insert_run, session_for


def test_the_table_exists_after_upgrade(tmp_path) -> None:
    engine = migrated_engine(tmp_path)
    assert "mf_watchlist_scores" in sa.inspect(engine).get_table_names()


@pytest.mark.parametrize("reason", ["watchlist_limit", "retention_floor"])
def test_the_stop_reason_is_admitted(tmp_path, reason: str) -> None:
    engine = migrated_engine(tmp_path)
    with session_for(engine) as session:
        insert_run(session, "run-m", status="completed")
        session.execute(
            sa.text("UPDATE mf_runs SET stop_reason = :r WHERE id = 'run-m'"), {"r": reason}
        )
        session.commit()
        assert session.execute(sa.text("SELECT stop_reason FROM mf_runs")).scalar() == reason


def test_an_unknown_stop_reason_is_still_refused(tmp_path) -> None:
    engine = migrated_engine(tmp_path)
    with session_for(engine) as session:
        insert_run(session, "run-m", status="completed")
        with pytest.raises(sa.exc.IntegrityError):
            session.execute(
                sa.text("UPDATE mf_runs SET stop_reason = 'nonsense' WHERE id = 'run-m'")
            )
            session.flush()


def test_the_downgrade_refuses_over_a_recorded_watchlist_stop(tmp_path) -> None:
    """The narrower CHECK cannot hold the run; the downgrade refuses rather than rewrite it."""
    from alembic import command
    from alembic.config import Config

    from tests.support.db import REPO_ROOT, _XArgs, database_url

    engine = migrated_engine(tmp_path)
    url = database_url(tmp_path)
    with session_for(engine) as session:
        insert_run(session, "run-m", status="completed")
        session.execute(sa.text("UPDATE mf_runs SET stop_reason = 'watchlist_limit'"))
        session.commit()
    engine.dispose()
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "alembic"))
    cfg.attributes["configure_logger"] = False
    cfg.cmd_opts = _XArgs(url)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="watchlist_limit"):
        # Straight to 0048's parent: 0048 is no longer the head (batch 2026-12-19).
        command.downgrade(cfg, "0047_wsp_time_split")
