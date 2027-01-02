"""A reused database resets to base over the rows a downgrade refuses (2026-12-18).

On PostgreSQL CI every test shares one database. ``test_migration_approval_batch.py`` reset it with
its own ``command.downgrade(cfg, "base")`` and so inherited an earlier test's
``mcp_client_connect`` approvals, which ``0045`` refuses to drop: it failed only when the shard
order put such a test before it. Every reset goes through ``support.reset_to_base``, which clears
the guarded rows first. This test leaves such a row behind and resets the same database.
"""

from __future__ import annotations

from pathlib import Path

import sqlalchemy as sa
from alembic import command

from tests.integration.test_migration_approval_batch import _config
from tests.support import db as support


def test_a_left_over_mcp_client_connect_approval_does_not_block_the_reset(tmp_path: Path) -> None:
    engine = support.migrated_engine(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO mf_approvals (id, action, executor_key, summary, payload, "
                "request_digest, requested_by, status, created_at, expires_at) VALUES "
                "('apr_left', 'mcp_client_connect', 'x', '{}', '{}', :d, 'agent:t', 'pending', "
                "CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            ),
            {"d": "0" * 64},
        )
    engine.dispose()
    cfg = _config(url)
    support.reset_to_base(cfg, url)  # refused by 0045 without the clearing
    command.upgrade(cfg, "head")
    again = support.make_engine(url)
    try:
        with again.connect() as conn:
            assert conn.execute(sa.text("SELECT COUNT(*) FROM mf_approvals")).scalar() == 0
    finally:
        again.dispose()
