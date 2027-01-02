"""Feature 034: an ``mlp_probe`` bundle imported for real (``wsp.bundles.import_bundle`` against
the fake miWorkbench), for the intake, settings and inspect tests. ``wsp_mlp_enabled`` is a
runtime setting; :func:`mlp_enabled` turns it on for one test."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from core import runtime_settings
from tests.integration.wsp.test_bundle_import import Env
from tests.integration.wsp.wsp_db import engine_at_head
from tests.support.fake_miworkbench import BASE, FakeMiWorkbench
from wsp.fixture_bundle import FixtureBundle, make_mlp_bundle, seal
from wsp.settings import WSPSettings
from wsp.weight_ops.hashing import file_sha256, tensor_sha256
from wsp.weight_ops.st_io import write_safetensors
from wsp.weight_ops.tensor import Tensor


@contextmanager
def mlp_enabled(on: bool = True) -> Iterator[None]:
    runtime_settings.apply({"wsp_mlp_enabled": on})
    try:
        yield
    finally:
        runtime_settings.reset()


class MlpEnv(Env):
    """:class:`Env` over an MLP fixture (``make_mlp_bundle``'s keywords pass through)."""

    def __init__(self, tmp_path: Path, **kwargs: Any) -> None:
        self.bundle = make_mlp_bundle(tmp_path / "src", **kwargs)
        self.fake = FakeMiWorkbench(self.bundle)
        self.engine = engine_at_head(tmp_path)
        self.factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.settings = WSPSettings(
            miworkbench_api_url=BASE, wsp_bundle_root=tmp_path / "wsp", wsp_providers_available=""
        )


def rewrite_heads(
    fb: FixtureBundle, change: Callable[[dict[str, Tensor]], dict[str, Tensor]]
) -> None:
    """Replace the head tensors with ``change(tensors)``: the heads file, its manifest entries and
    the seal are rewritten to agree, so only the import's kind and shape checks can refuse it."""
    tensors = change(dict(fb.tensors))
    heads = next(e for e in fb.manifest["files"] if e["role"] == "heads")
    path = fb.root / heads["name"]
    write_safetensors(path, tensors)
    heads["sha256"], heads["bytes"] = file_sha256(path), path.stat().st_size
    flags = {t["name"]: t["editable"] for t in fb.manifest["tensors"]}
    fb.manifest["tensors"] = [
        {
            "name": name,
            "shape": list(t.shape),
            "dtype": t.dtype,
            "sha256": tensor_sha256(t.bits),
            "editable": flags.get(name, True),
        }
        for name, t in tensors.items()
    ]
    fb.tensors = tensors
    seal(fb.manifest)


@pytest.fixture()
def mlp_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[MlpEnv, TestClient]]:
    from api.app import create_app
    from api.deps import session_dependency
    from tests.support.jobs import session_for
    from wsp.settings import get_wsp_settings

    env = MlpEnv(tmp_path)
    with mlp_enabled():
        assert env.run()[0] == "imported"
    monkeypatch.setenv("WSP_BUNDLE_ROOT", str(env.settings.wsp_bundle_root))
    get_wsp_settings.cache_clear()
    app = create_app()

    def one_session() -> Any:
        with session_for(env.engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    yield env, TestClient(app, raise_server_exceptions=False)
    get_wsp_settings.cache_clear()
    env.engine.dispose()
