"""Migration ``0049_folds`` (feature 026, FTASKS 1.2; re-parented onto 027's ``0048`` in batch
2026-12-19): on a database at ``0048`` the upgrade keeps every checkpoint row, admits a fold row
with a null signal source, still refuses a null source without a fold, and the downgrade runs on
a database with no fold rows and refuses with one. Runs on SQLite, and on PostgreSQL when
``MIFORGE_TEST_DATABASE_URL`` names one."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import config, engine_at_head, insert

REVISION = "0049_folds"
BEFORE = "0048_watchlist_scores"


def _checkpoint(**kw: object) -> dict[str, object]:
    row: dict[str, object] = {
        "name": "m:run-old:step-5",
        "run_id": "run-old",
        "step": 5,
        "domain": None,
        "domain_state": "asserted_null",
        "signal_source": "corpus",
        "parent": None,
        "base_model": "m",
        "weights_sha256": "0" * 64,
        "manifest_sha256": "1" * 64,
        "path": "run-old/step-000005",
        "created_at": "2026-12-18 00:00:00+00:00",
    }
    row.update(kw)
    return row


@pytest.fixture()
def at_0047(tmp_path) -> Iterator[str]:  # type: ignore[no-untyped-def]
    engine = engine_at_head(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    command.downgrade(config(url), BEFORE)
    with sa.create_engine(url).begin() as conn:
        insert(conn, "mf_checkpoints", **_checkpoint())
    yield url
    # A shared PostgreSQL outlives the test: leave no row that blocks another file's downgrade.
    engine = sa.create_engine(url)
    with engine.begin() as conn:
        if "mf_folds" in sa.inspect(conn).get_table_names():
            conn.execute(sa.text("DELETE FROM mf_folds"))
        conn.execute(sa.text("DELETE FROM mf_checkpoints"))
        conn.execute(sa.text("DELETE FROM mf_approvals WHERE id IN ('apr_x', 'apr_y')"))
    engine.dispose()
    command.upgrade(config(url), "head")


def _fold(**kw: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "fold_aaaaaaaaaaaa",
        "checkpoint_name": "m:fold_aaaaaaaaaaaa:step-0",
        "base_checkpoint_name": "m:run-old:step-5",
        "base_weights_sha256": "0" * 64,
        "intervention_record_id": "r",
        "profile_id": "jp_1",
        "profile_sha256": "2" * 64,
        "lens_sha256": "3" * 64,
        "gate_decision": "go",
        "gate_record_digest": "4" * 64,
        "primitive": "projective_ablation",
        "layer_scope": '{"kind": "write", "layers": [0]}',
        "role": "fold",
        "outcome": "written",
        "equivalence": "unproven",
    }
    row.update(kw)
    return row


def test_upgrade_keeps_rows_and_admits_a_fold(at_0047: str) -> None:
    command.upgrade(config(at_0047), REVISION)
    engine = sa.create_engine(at_0047)
    with engine.begin() as conn:
        assert conn.execute(sa.text("SELECT COUNT(*) FROM mf_checkpoints")).scalar_one() == 1
        insert(
            conn,
            "mf_checkpoints",
            **_checkpoint(
                name="m:fold_aaaaaaaaaaaa:step-0",
                run_id="fold_aaaaaaaaaaaa",
                step=0,
                signal_source=None,
                fold_id="fold_aaaaaaaaaaaa",
            ),
        )
        insert(conn, "mf_folds", **_fold())
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        insert(conn, "mf_checkpoints", **_checkpoint(name="m:x:step-1", signal_source=None))
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        insert(conn, "mf_folds", **_fold(id="fold_b", gate_decision="go_at_larger_scale"))
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        insert(
            conn,
            "mf_approvals",
            id="apr_x",
            action="not_an_action",
            executor_key="k",
            summary="{}",
            payload="{}",
            request_digest="0" * 64,
            requested_by="agent:t",
            status="pending",
            expires_at="2026-12-19 00:00:00+00:00",
        )
    with engine.begin() as conn:
        insert(
            conn,
            "mf_approvals",
            id="apr_y",
            action="intervention_fold",
            executor_key="k",
            summary="{}",
            payload="{}",
            request_digest="0" * 64,
            requested_by="agent:t",
            status="pending",
            expires_at="2026-12-19 00:00:00+00:00",
        )


def test_downgrade_refuses_with_fold_rows(at_0047: str) -> None:
    command.upgrade(config(at_0047), REVISION)
    with sa.create_engine(at_0047).begin() as conn:
        insert(conn, "mf_folds", **_fold())
    with pytest.raises(RuntimeError, match="mf_folds rows"):
        command.downgrade(config(at_0047), BEFORE)


def test_downgrade_without_folds_restores_0047(at_0047: str) -> None:
    command.upgrade(config(at_0047), REVISION)
    command.downgrade(config(at_0047), BEFORE)
    engine = sa.create_engine(at_0047)
    assert "mf_folds" not in sa.inspect(engine).get_table_names()
    assert "fold_id" not in {c["name"] for c in sa.inspect(engine).get_columns("mf_checkpoints")}
    with engine.begin() as conn:
        assert conn.execute(sa.text("SELECT COUNT(*) FROM mf_checkpoints")).scalar_one() == 1
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        insert(conn, "mf_checkpoints", **_checkpoint(name="m:x:step-1", signal_source=None))
