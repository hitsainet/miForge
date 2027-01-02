"""Feature 025 (FR-025.1 to FR-025.3; FTASKS 1.2, 1.3, 1.5): a J-Lens bundle of each kind imports
behind ``WSP_JLENS_ENABLED``, its practice files and parity are checked, and a pickled file is
refused by name before any read. Controls: M1, M14, M15."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker

from core import runtime_settings
from tests.integration.wsp.wsp_db import engine_at_head
from tests.support.fake_miworkbench import BASE, FakeMiWorkbench
from tests.support.wsp_fixtures import make_lens_bundle, seal
from wsp import bundles
from wsp.settings import WSPSettings
from wsp.weight_ops.hashing import file_sha256


class Env:
    def __init__(self, tmp_path: Path, kind: str) -> None:
        self.bundle = make_lens_bundle(tmp_path / "src", kind=kind)
        self.fake = FakeMiWorkbench(self.bundle)
        self.engine = engine_at_head(tmp_path)
        self.factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.settings = WSPSettings(
            miworkbench_api_url=BASE, wsp_bundle_root=tmp_path / "wsp", wsp_providers_available=""
        )

    @property
    def manifest(self) -> dict[str, Any]:
        return self.fake.manifest if self.fake.manifest is not None else self.bundle.manifest

    def run(self) -> tuple[str, dict[str, Any]]:
        m = self.manifest
        body = {
            "owner": "miworkbench",
            "bundle_id": m["bundle_id"],
            "bundle_sha256": m["bundle_sha256"],
        }
        with self.factory() as session:
            row, _ = bundles.request_import(
                session, body, received_by="operator", settings=self.settings
            )
            session.commit()
            outcome = bundles.import_bundle(
                session, row.bundle_sha256, settings=self.settings, transport=self.fake.transport()
            )
            session.commit()
        with self.engine.connect() as conn:
            got = conn.execute(sa.text("SELECT * FROM mf_wsp_bundles")).mappings().one()
        row = dict(got)
        if isinstance(row["import_failure"], str):
            row["import_failure"] = json.loads(row["import_failure"])
        return outcome, row


@pytest.fixture()
def jlens_on() -> Iterator[None]:
    runtime_settings.apply({"wsp_jlens_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture(params=["jlens_layers", "jlens_watchlist"])
def env(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Env]:
    runtime_settings.reset()
    e = Env(tmp_path, request.param)
    yield e
    e.engine.dispose()
    runtime_settings.reset()


def test_a_lens_bundle_imports_with_the_setting_on(env: Env, jlens_on: None) -> None:
    outcome, row = env.run()
    assert outcome == "imported", row["import_failure"]
    assert row["bundle_kind"] == env.manifest["bundle_kind"]
    assert row["artifact_kind"] == env.manifest["identity"]["artifact_kind"]
    assert row["layer"] == env.manifest["identity"]["layers"][0]


def test_a_lens_bundle_is_refused_with_the_setting_off(env: Env) -> None:
    outcome, row = env.run()
    assert outcome == "failed:wsp_phase_not_enabled"
    assert "WSP_JLENS_ENABLED" in row["import_failure"]["message"]
    assert env.fake.requests == env.fake.requests[:1]  # nothing fetched past the manifest


def test_a_pt_file_in_a_lens_bundle_is_refused_by_name_before_any_read(
    env: Env, jlens_on: None
) -> None:
    manifest = json.loads(json.dumps(env.bundle.manifest))
    (env.bundle.root / "heads.pt").write_bytes((env.bundle.root / "heads.safetensors").read_bytes())
    for entry in manifest["files"]:
        if entry["role"] == "heads":
            entry["name"] = "heads.pt"
    env.fake.manifest = seal(manifest)
    outcome, row = env.run()
    assert outcome == "failed:wsp_bundle_format_refused"
    assert "heads.pt" in row["import_failure"]["message"]
    assert env.fake.requests == env.fake.requests[:1]


def test_a_permuted_lens_activation_fails_parity(env: Env, jlens_on: None) -> None:
    """The lens evaluator reproduces the plain-Python reference; a shuffled activation file (same
    bytes count, resealed) must not."""
    manifest = json.loads(json.dumps(env.bundle.manifest))
    path = env.bundle.paths_by_role["practice_activations"]
    values = np.frombuffer(path.read_bytes(), dtype="<f4").copy()
    path.write_bytes(values[::-1].tobytes())
    for entry in manifest["files"]:
        if entry["role"] == "practice_activations":
            entry["sha256"] = file_sha256(path)
    env.fake.manifest = seal(manifest)
    outcome, _row = env.run()
    assert outcome == "failed:wsp_bundle_parity_failed"
