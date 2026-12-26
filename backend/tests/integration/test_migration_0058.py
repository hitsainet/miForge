"""Migration 0058: a saved base indexes with a null signal source; nothing else may.

The widened CHECK admits ``imported_from IS NOT NULL``, keeps every other row's source required,
survives the SQLite rebuild with the table's indexes, and the downgrade refuses while a saved base
is indexed rather than narrowing the CHECK under it or forgetting it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import NOW, config, engine_at_head, insert

BEFORE = "0057_wsp_evaluate_requested"


def _row(conn: sa.Connection, name: str, **over: Any) -> None:
    values: dict[str, Any] = {
        "name": name,
        "run_id": "import-base",
        "step": 0,
        "domain": None,
        "domain_state": "asserted_null",
        "signal_source": "corpus",
        "parent": None,
        "base_model": "local:/d@abc",
        "weights_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "path": "/x",
        "created_at": NOW,
    }
    values.update(over)
    insert(conn, "mf_checkpoints", **values)


IMPORTED = json.dumps({"source_kind": "local_directory", "source": "/d"})


def test_a_saved_base_alone_may_carry_a_null_source(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        _row(conn, "a", signal_source=None, imported_from=IMPORTED)
        _row(conn, "b")
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _row(conn, "c", signal_source=None)
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _row(conn, "d", step=-1, imported_from=IMPORTED)  # the other CHECKs survived
    names = {ix["name"] for ix in sa.inspect(engine).get_indexes("mf_checkpoints")}
    assert {"ix_mf_checkpoints_fold_id", "ix_mf_checkpoints_run_id_step"} <= names
    engine.dispose()


def test_the_downgrade_refuses_over_a_saved_base_and_runs_without_one(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    with engine.begin() as conn:
        _row(conn, "a", signal_source=None, imported_from=IMPORTED)
    cfg = config(url)
    with pytest.raises(RuntimeError, match="checkpoint_downgrade_refused"):
        command.downgrade(cfg, BEFORE)
    with engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM mf_checkpoints")
    command.downgrade(cfg, BEFORE)
    cols = {c["name"] for c in sa.inspect(engine).get_columns("mf_checkpoints")}
    assert "imported_from" not in cols
    command.upgrade(cfg, "head")
    engine.dispose()
