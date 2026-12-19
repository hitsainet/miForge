"""Migration ``0046_enh018_math_fixes`` (feature 028, FTDD section 2; FTASKS 11.1): on a database
seeded at ``0045``, the upgrade adds every column null (never back-filled), indexed where the
re-run list filters, and the pre-028 rows then appear in the list; the downgrade drops exactly
those columns and keeps the rows. Runs on SQLite, and on PostgreSQL when
``MIFORGE_TEST_DATABASE_URL`` names one.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy.orm import Session

from tests.integration.wsp.wsp_db import NOW, config, engine_at_head, insert

REVISION = "0046_enh018_math_fixes"
BEFORE = "0045_mcp_client_approval"
LABELLED = ("mf_runs", "mf_checkpoints", "mf_adapters", "mf_merges", "mf_wsp_verdicts")
ADDED = {
    **{table: {"math_fix_version"} for table in LABELLED},
    "mf_merges": {"math_fix_version", "parity_max_abs_logit_diff", "parity_dtype"},
    "mf_scores": {"interval_low", "interval_high"},
}


def _columns(engine: sa.Engine, table: str) -> set[str]:
    return {c["name"] for c in sa.inspect(engine).get_columns(table)}


def _indexes(engine: sa.Engine, table: str) -> set[str]:
    return {str(i["name"]) for i in sa.inspect(engine).get_indexes(table)}


@pytest.fixture()
def at_0045(tmp_path) -> Iterator[str]:  # type: ignore[no-untyped-def]
    engine = engine_at_head(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    command.downgrade(config(url), BEFORE)
    old = sa.create_engine(url)
    for table, columns in ADDED.items():
        assert not columns & _columns(old, table), table
    with old.begin() as conn:
        insert(
            conn,
            "mf_runs",
            id="run-old",
            status="pending",
            run_type="change",
            definition_resolved='{"run_configuration": {"warmup_steps": 5}}',
        )
        insert(
            conn,
            "mf_checkpoints",
            name="m:run-old:5",
            run_id="run-old",
            step=5,
            domain_state="asserted_null",
            signal_source="reward",
            base_model="m",
            weights_sha256="a" * 64,
            manifest_sha256="a" * 64,
            path="p",
            created_at=NOW,
        )
    old.dispose()
    yield url
    command.upgrade(config(url), "head")


def test_the_upgrade_adds_every_column_null_and_indexed(at_0045: str) -> None:
    command.upgrade(config(at_0045), REVISION)
    engine = sa.create_engine(at_0045)
    try:
        for table, columns in ADDED.items():
            assert columns <= _columns(engine, table), table
        for table in LABELLED:
            assert f"ix_{table}_math_fix_version" in _indexes(engine, table), table
        with engine.connect() as conn:
            assert conn.execute(sa.text("SELECT math_fix_version FROM mf_runs")).all() == [(None,)]
            assert conn.execute(sa.text("SELECT math_fix_version FROM mf_checkpoints")).all() == [
                (None,)
            ]
        from services.rerun_list import rerun_list

        # The ORM is the head's: a later revision's column (0048's ``fold_id``) must exist
        # before the re-run list reads the models. The rows are the ones seeded at 0045.
        command.upgrade(config(at_0045), "head")
        with Session(engine) as session:
            listed = {(i["kind"], i["id"]) for i in rerun_list(session)["items"]}
        assert listed == {("run", "run-old"), ("checkpoint", "m:run-old:5")}
    finally:
        engine.dispose()


def test_the_downgrade_drops_exactly_the_new_columns_and_keeps_the_rows(at_0045: str) -> None:
    engine = sa.create_engine(at_0045)
    before = {table: _columns(engine, table) for table in ADDED}
    engine.dispose()
    command.upgrade(config(at_0045), REVISION)
    command.downgrade(config(at_0045), BEFORE)
    engine = sa.create_engine(at_0045)
    try:
        assert {table: _columns(engine, table) for table in ADDED} == before
        with engine.connect() as conn:
            assert conn.execute(sa.text("SELECT id FROM mf_runs")).scalars().all() == ["run-old"]
            assert conn.execute(sa.text("SELECT name FROM mf_checkpoints")).scalars().all() == [
                "m:run-old:5"
            ]
    finally:
        engine.dispose()
