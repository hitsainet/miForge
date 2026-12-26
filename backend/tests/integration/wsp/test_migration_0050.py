"""Migration ``0050_wsp_jlens_kinds`` (feature 025, FTASKS 1.2): the bundle-kind CHECK admits each
J-Lens kind after the upgrade and refuses it before; rows and the runs that reference them survive
the SQLite rebuild; the downgrade refuses while a lens bundle exists and narrows the CHECK once none
does. Runs on SQLite, and on PostgreSQL when ``MIFORGE_TEST_DATABASE_URL`` names one."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from alembic import command

from tests.integration.wsp.wsp_db import bundle_row, config, engine_at_head, insert, run_row

REVISION = "0050_wsp_jlens_kinds"
BEFORE = "0049_folds"
LENS = "b" * 64


@pytest.fixture()
def at_0047(tmp_path) -> Iterator[str]:  # type: ignore[no-untyped-def]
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


def _lens_row(conn: sa.Connection, kind: str, sha: str = LENS) -> None:
    insert(
        conn,
        "mf_wsp_bundles",
        bundle_sha256=sha,
        owner="miworkbench",
        bundle_id=f"wsb_{kind[:6]}{sha[:6]}",
        bundle_kind=kind,
        artifact_kind="jlens_lens" if kind == "jlens_layers" else "jlens_watchlist",
        artifact_id="lens",
        detector_digest=None,
        model="m",
        layer=3,
        sensitivity_value="not_sensitive",
        manifest="{}",
        bytes=1,
        import_status="imported",
        received_at="2026-12-18T00:00:00+00:00",
        received_by="operator",
    )


@pytest.mark.parametrize("kind", ["jlens_layers", "jlens_watchlist"])
def test_the_check_refuses_a_lens_kind_before_and_admits_it_after(at_0047: str, kind: str) -> None:
    engine = sa.create_engine(at_0047)
    with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
        _lens_row(conn, kind)
    engine.dispose()
    command.upgrade(config(at_0047), REVISION)
    engine = sa.create_engine(at_0047)
    try:
        with engine.begin() as conn:
            _lens_row(conn, kind)
        with engine.connect() as conn:
            kinds = conn.execute(sa.text("SELECT bundle_kind FROM mf_wsp_bundles")).scalars().all()
            runs = conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar()
        assert sorted(kinds) == sorted(["linear_probe", kind])
        assert runs == 1
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
            _lens_row(conn, "jlens_everything", sha="c" * 64)
    finally:
        engine.dispose()


def test_the_downgrade_refuses_while_a_lens_bundle_exists(at_0047: str) -> None:
    command.upgrade(config(at_0047), REVISION)
    engine = sa.create_engine(at_0047)
    with engine.begin() as conn:
        _lens_row(conn, "jlens_layers")
    engine.dispose()
    with pytest.raises(RuntimeError, match="1 J-Lens bundle"):
        command.downgrade(config(at_0047), BEFORE)
    engine = sa.create_engine(at_0047)
    with engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_wsp_bundles WHERE bundle_kind = 'jlens_layers'"))
    engine.dispose()
    command.downgrade(config(at_0047), BEFORE)
    engine = sa.create_engine(at_0047)
    try:
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as conn:
            _lens_row(conn, "jlens_watchlist")
        with engine.connect() as conn:
            assert conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar() == 1
    finally:
        engine.dispose()
