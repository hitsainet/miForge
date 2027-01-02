"""Migration ``0068_wsp_mlp_kind`` (feature 034, FTASKS 1.4): the bundle-kind CHECK admits
``mlp_probe`` after the upgrade and refuses it before; rows and the runs that reference them survive
the SQLite rebuild; the downgrade refuses while an MLP bundle exists, naming the count, and narrows
the CHECK once none does; the append-only triggers are the same set before and after. Runs on
SQLite, and on PostgreSQL when ``MIFORGE_TEST_DATABASE_URL`` names one."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import bundle_row, config, engine_at_head, insert, run_row

REVISION = "0068_wsp_mlp_kind"
BEFORE = "0067_wsp_measure_devices"
MLP = "d" * 64


@pytest.fixture()
def at_0067(tmp_path) -> Iterator[str]:  # type: ignore[no-untyped-def]
    engine = engine_at_head(tmp_path)
    url = engine.url.render_as_string(hide_password=False)
    engine.dispose()
    command.downgrade(config(url), BEFORE)
    old = sa.create_engine(url)
    with old.begin() as conn:
        bundle_row(conn)
        run_row(conn)
    old.dispose()
    yield url
    command.upgrade(config(url), "head")


def _mlp_row(conn: sa.Connection, sha: str = MLP, kind: str = "mlp_probe") -> None:
    insert(
        conn,
        "mf_wsp_bundles",
        bundle_sha256=sha,
        owner="miworkbench",
        bundle_id=f"wsb_mlp{sha[:6]}",
        bundle_kind=kind,
        artifact_kind="probe",
        artifact_id="probe",
        detector_digest=None,
        model="m",
        layer=3,
        sensitivity_value="not_sensitive",
        manifest="{}",
        bytes=1,
        import_status="imported",
        received_at="2026-12-27T00:00:00+00:00",
        received_by="operator",
    )


def _triggers(url: str) -> list[str]:
    engine = sa.create_engine(url)
    try:
        with engine.connect() as conn:
            if conn.dialect.name == "sqlite":
                rows = conn.execute(
                    sa.text("SELECT name FROM sqlite_master WHERE type = 'trigger'")
                ).scalars()
            else:
                rows = conn.execute(
                    sa.text(
                        "SELECT tgname FROM pg_trigger WHERE NOT tgisinternal "
                        "AND tgrelid::regclass::text LIKE 'mf_wsp_%'"
                    )
                ).scalars()
            return sorted(rows)
    finally:
        engine.dispose()


def test_the_check_refuses_mlp_before_and_admits_it_after(at_0067: str) -> None:
    engine = sa.create_engine(at_0067)
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _mlp_row(conn)
    engine.dispose()
    command.upgrade(config(at_0067), REVISION)
    engine = sa.create_engine(at_0067)
    try:
        with engine.begin() as conn:
            _mlp_row(conn)
        with engine.connect() as conn:
            kinds = conn.execute(sa.text("SELECT bundle_kind FROM mf_wsp_bundles")).scalars().all()
            runs = conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar()
        assert sorted(kinds) == ["linear_probe", "mlp_probe"]
        assert runs == 1
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
            _mlp_row(conn, sha="c" * 64, kind="mlp_everything")
    finally:
        engine.dispose()


def test_the_downgrade_refuses_while_an_mlp_bundle_exists_naming_the_count(at_0067: str) -> None:
    command.upgrade(config(at_0067), REVISION)
    engine = sa.create_engine(at_0067)
    with engine.begin() as conn:
        _mlp_row(conn)
        _mlp_row(conn, sha="e" * 64)
    engine.dispose()
    with pytest.raises(RuntimeError, match="2 MLP probe bundle"):
        command.downgrade(config(at_0067), BEFORE)
    engine = sa.create_engine(at_0067)
    with engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_wsp_bundles WHERE bundle_kind = 'mlp_probe'"))
    engine.dispose()
    command.downgrade(config(at_0067), BEFORE)
    engine = sa.create_engine(at_0067)
    try:
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
            _mlp_row(conn)
        with engine.connect() as conn:
            assert conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar() == 1
    finally:
        engine.dispose()


def test_the_append_only_triggers_are_the_same_set_before_and_after(at_0067: str) -> None:
    before = _triggers(at_0067)
    command.upgrade(config(at_0067), REVISION)
    after = _triggers(at_0067)
    assert before and before == after


def test_every_column_and_its_value_survives_the_rebuild(at_0067: str) -> None:
    """Review 034-M: the SQLite rebuild copies the table as ``_mf_wsp_bundles`` declares it, so a
    column missing there is DROPPED with its data (control: ``parity_device`` removed from the
    declared table -> red). Compared column by column against the table at 0067."""
    engine = sa.create_engine(at_0067)
    try:
        with engine.begin() as conn:
            conn.execute(
                sa.text("UPDATE mf_wsp_bundles SET parity_device = :v"),
                {"v": '{"kind": "cuda", "gpu_uuid": "GPU-x"}'},
            )
        before = {c["name"] for c in sa.inspect(engine).get_columns("mf_wsp_bundles")}
        with engine.connect() as conn:
            row_before = dict(
                conn.execute(sa.text("SELECT * FROM mf_wsp_bundles")).mappings().one()
            )
    finally:
        engine.dispose()
    command.upgrade(config(at_0067), REVISION)
    engine = sa.create_engine(at_0067)
    try:
        after = {c["name"] for c in sa.inspect(engine).get_columns("mf_wsp_bundles")}
        with engine.connect() as conn:
            row_after = dict(conn.execute(sa.text("SELECT * FROM mf_wsp_bundles")).mappings().one())
    finally:
        engine.dispose()
    assert after == before
    assert row_after == row_before
