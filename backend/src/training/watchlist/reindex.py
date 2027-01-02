"""Rebuilding ``mf_watchlist_scores`` from the run log  (feature 027; ADR-004).

The run log's ``watchlist`` blocks are the record; this deletes a run's rows and re-inserts them
through :func:`training.watchlist.hook.index_block`, the function the live hook writes with, so
the rebuilt index equals the live one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import sqlalchemy as sa

from training import run_log
from training.watchlist.hook import BLOCK, index_block
from training.watchlist.tables import WATCHLIST_SCORES


def rebuild_watchlist_index(session: Any, *, log_root: Path, run_id: str) -> int:
    """Rebuild one run's rows. Returns how many were written; a run with no log writes none."""
    path = run_log.run_log_path(log_root, run_id)
    if not path.is_file():
        # KEPT, not emptied (review, 2026-12-24): an absent log is no evidence the run wrote
        # no watchlist scores, so its rows stay as they are.
        return 0
    session.execute(sa.delete(WATCHLIST_SCORES).where(WATCHLIST_SCORES.c.run_id == run_id))
    written = 0
    for block in run_log.read_blocks(path, block=BLOCK):
        written += index_block(session, block)
    return written


__all__ = ["rebuild_watchlist_index"]
