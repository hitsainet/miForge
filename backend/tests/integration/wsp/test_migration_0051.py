"""Migration ``0051_wsp_a2_controls`` (016 A2, D32 and D33; placeholder number): the held-out use
key gains ``experiment`` (two experiments count apart, old rows land in ``''``), ``value_known``
admits ``mixed`` and still refuses others, and the downgrade narrows both back but refuses while a
row would be lost. Runs on SQLite, and on PostgreSQL when ``MIFORGE_TEST_DATABASE_URL`` names one.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import (
    HEX,
    NOW,
    bundle_row,
    config,
    engine_at_head,
    insert,
    run_row,
)

REVISION = "0051_wsp_a2_controls"
BEFORE = "0050_wsp_jlens_kinds"


def _use(conn: sa.Connection, name: str, experiment: str | None = None, uses: int = 1) -> None:
    values = {
        "owner": "o",
        "set_name": name,
        "row_ids_sha256": HEX,
        "heldout_uses": uses,
        "last_used_at": NOW,
    }
    if experiment is not None:
        values["experiment"] = experiment
    insert(conn, "mf_wsp_heldout_uses", **values)


def _verdict(conn: sa.Connection, verdict_id: str, value: str) -> None:
    insert(
        conn,
        "mf_wsp_verdicts",
        verdict_id=verdict_id,
        candidate_id="wspc_000000000001",
        request_sha256=verdict_id.ljust(64, "0")[:64],
        value=value,
        document="{}",
        snapshot=b"x",
        run_sha256=HEX,
        scorer_owner="o",
        created_at=NOW,
    )


def _candidate(conn: sa.Connection) -> None:
    bundle_row(conn)
    run_row(conn)
    insert(
        conn,
        "mf_wsp_candidates",
        candidate_id="wspc_000000000001",
        run_id="wsp_000000000001",
        parent_kind="bundle",
        parent_ref=HEX,
        bundle_base_sha256=HEX,
        patch_sha256=HEX,
        changed_entries=1,
        tensors="{}",
        created_at=NOW,
    )


def test_two_experiments_count_apart_on_one_set(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        _use(conn, "s", "exp-a")
        _use(conn, "s", "exp-b")
        _use(conn, "s")  # the default experiment ''
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _use(conn, "s", "exp-a")  # the key is (owner, set, digest, experiment)
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _use(conn, "t", "exp-a", uses=-1)  # the CHECK survived the rebuild
    engine.dispose()


def test_value_known_admits_mixed_and_still_refuses_others(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        _candidate(conn)
        _verdict(conn, "v1", "mixed")
        _verdict(conn, "v2", "improved")
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _verdict(conn, "v3", "mixed:recall")
    names = {ix["name"] for ix in sa.inspect(engine).get_indexes("mf_wsp_verdicts")}
    assert "ix_mf_wsp_verdicts_math_fix_version" in names
    engine.dispose()


def test_an_old_use_row_lands_in_the_default_experiment(tmp_path) -> None:
    engine = engine_at_head(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    command.downgrade(config(url), BEFORE)
    down = sa.create_engine(url)
    with down.begin() as conn:
        _use(conn, "s", uses=7)
    with pytest.raises(sa.exc.IntegrityError), down.begin() as conn:
        _candidate(conn)
        _verdict(conn, "v1", "mixed")  # narrowed back
    down.dispose()
    command.upgrade(config(url), REVISION)
    up = sa.create_engine(url)
    with up.connect() as conn:
        rows = conn.execute(
            sa.text("SELECT set_name, experiment, heldout_uses FROM mf_wsp_heldout_uses")
        ).all()
    assert [tuple(r) for r in rows] == [("s", "", 7)]
    up.dispose()


@pytest.mark.parametrize("blocker", ["mixed", "experiment"])
def test_the_downgrade_refuses_while_a_row_would_be_lost(tmp_path, blocker: str) -> None:
    engine = engine_at_head(tmp_path)
    with engine.begin() as conn:
        if blocker == "mixed":
            _candidate(conn)
            _verdict(conn, "v1", "mixed")
        else:
            _use(conn, "s", "exp-a")
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    with pytest.raises(RuntimeError, match="cannot be downgraded"):
        command.downgrade(config(url), BEFORE)
    check = sa.create_engine(url)
    with check.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_wsp_verdicts"))
        conn.execute(sa.text("DELETE FROM mf_wsp_heldout_uses"))
    check.dispose()
    command.downgrade(config(url), BEFORE)  # the control: with the rows gone, it downgrades
