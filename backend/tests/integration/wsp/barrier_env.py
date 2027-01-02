"""Feature 034-B: a ``barrier_probe`` bundle imported for real (``wsp.bundles.import_bundle``
against the fake miWorkbench), for the kind, settings, intake and judgeable tests; and
:func:`barrier_world`, ``test_dispatch``'s world (the real freeze, driver and intake) on a barrier
bundle. ``wsp_barrier_enabled`` is a runtime setting; :func:`barrier_enabled` turns it on."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from core import runtime_settings
from tests.integration.wsp.test_bundle_import import Env
from tests.integration.wsp.test_dispatch import World, build_world
from tests.integration.wsp.test_runs_lifecycle import _store
from tests.integration.wsp.wsp_db import engine_at_head
from tests.support.fake_miworkbench import BASE, FakeMiWorkbench
from wsp.fixture_bundle import make_barrier_bundle
from wsp.settings import WSPSettings, get_wsp_settings


@contextmanager
def barrier_enabled(on: bool = True) -> Iterator[None]:
    runtime_settings.apply({"wsp_barrier_enabled": on})
    try:
        yield
    finally:
        runtime_settings.reset()


class BarrierEnv(Env):
    """:class:`Env` over a barrier fixture (``make_barrier_bundle``'s keywords pass through)."""

    def __init__(self, tmp_path: Path, **kwargs: Any) -> None:
        self.bundle = make_barrier_bundle(tmp_path / "src", **kwargs)
        self.fake = FakeMiWorkbench(self.bundle)
        self.engine = engine_at_head(tmp_path)
        self.factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.settings = WSPSettings(
            miworkbench_api_url=BASE, wsp_bundle_root=tmp_path / "wsp", wsp_providers_available=""
        )


@contextmanager
def serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> Iterator[tuple[BarrierEnv, TestClient]]:
    """A barrier bundle (``make_barrier_bundle``'s keywords) imported for real, and the app on
    its database (the weight-ops routes)."""
    from api.app import create_app
    from api.deps import session_dependency
    from tests.support.jobs import session_for

    env = BarrierEnv(tmp_path, **kwargs)
    with barrier_enabled():
        outcome, row = env.run()
        assert outcome == "imported", row.get("import_failure")
    monkeypatch.setenv("WSP_BUNDLE_ROOT", str(env.settings.wsp_bundle_root))
    get_wsp_settings.cache_clear()
    app = create_app()

    def one_session() -> Any:
        with session_for(env.engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    try:
        yield env, TestClient(app, raise_server_exceptions=False)
    finally:
        get_wsp_settings.cache_clear()
        env.engine.dispose()


@pytest.fixture()
def barrier_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[BarrierEnv, TestClient]]:
    """An imported barrier bundle (the fixture's defaults) and the app on its database."""
    with serving(tmp_path, monkeypatch) as served:
        yield served


#: The objective every barrier repair must name (FR-034.22); the world's start body carries it.
OBJECTIVE = "fewer_false_fires"


@pytest.fixture()
def barrier_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[World, dict[str, Any]]]:
    """``test_dispatch``'s world on a stored barrier bundle (``make_barrier_bundle`` defaults: K
    = 3, widths (6, 4), an ``operator_mark`` basis), the setting on for the whole test; yields
    ``(world, manifest)``."""
    with barrier_enabled():
        world = build_world(tmp_path, monkeypatch, maker=lambda root: make_barrier_bundle(root))
        manifest = _store(world, tmp_path)
        world.body = {**world.body, "barrier_objective": OBJECTIVE}
        yield world, manifest
        world.engine.dispose()
        get_wsp_settings.cache_clear()
