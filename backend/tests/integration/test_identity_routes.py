"""``weights_identity`` on every single-artifact read and through each tool  (FR-024.3; M1, M2).

Four reads, each asserted twice: on the route, and through its tool in the **live registry**
(``build_server``) with the network replaced by the live app, asserting the request path, one
call, and an identity equal to the one the artifact's **manifest on disk** gives.

* ``GET /runs/{run_id}/checkpoints/{step}`` - ``forge_get_checkpoint``;
* ``GET /adapters/{name}`` - ``forge_get_adapter``;
* ``GET /merges`` (written rows: ``result_weights_identity``) - ``forge_list_merges``;
* ``GET /runs/{run_id}`` for an attached run - ``forge_get_run``.

Artifacts come from the real writers (F5, F8, the merge fixture) and are indexed by
``reindex``; the merge row by F8's own ``merge_record.record``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.deps import session_dependency
from core.config import reset_settings
from models.checkpoint import Checkpoint
from models.run import Run
from services import weights_identity
from tests.support import db as support
from tests.support import live_mcp
from tests.support import tree as forest

ATTACHED = "run-attached"
STATUS = {
    "attached": True,
    "weights_state": "clean",
    "resident_model": "LFM2-1.2B",
    "holder": None,
    "stale": False,
    "manifest_sha256": "a" * 64,
    "steps_since_load": 4,
    "observed_at": "2026-12-09T20:00:00+00:00",
}


@pytest.fixture()
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    root = tmp_path / "checkpoints"
    root.mkdir()
    monkeypatch.setenv("CHECKPOINT_ROOT", str(root))
    reset_settings()
    engine = support.migrated_engine(tmp_path / "db")

    base = forest.root_checkpoint(root, run_id="run-base", step=10)
    adapter_doc = forest.adapter(root, base=base, run_id="run-ad", step=5)
    merged = forest.merged_checkpoint(root, base=base, adapter_document=adapter_doc)
    forest.indexed(engine, root, run_ids=("run-base", "run-ad", "run-merged"))

    from services import merge_record
    from tests.support.jobs import insert_run
    from training.runtypes.adapters.merge import MergeOutcome

    with support.session_for(engine) as session:
        insert_run(
            session,
            ATTACHED,
            definition_submitted={"model_source": {"mode": "attach"}},
        )
        runs = Run.__table__
        session.execute(
            runs.update()
            .where(runs.c.id == ATTACHED)
            .values(hotupdate_base_url="http://miserver:8000", hotupdate_status=STATUS)
        )
        merge_record.record(
            session,
            MergeOutcome(
                adapter_name=adapter_doc["name"],
                adapter_step=adapter_doc["step"],
                adapter_manifest_sha256=merged.manifest["merged_adapter"]["manifest_sha256"],
                base_checkpoint_name=base.name,
                result_checkpoint_name=merged.name,
                outcome="written",
                refusal_code=None,
            ),
        )
        session.commit()

    app = create_app()

    def one_session():  # type: ignore[no-untyped-def]
        with support.session_for(engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    client = TestClient(app, raise_server_exceptions=False)
    try:
        yield {
            "client": client,
            "app": app,
            "engine": engine,
            "base": base,
            "adapter": adapter_doc,
            "merged": merged,
            "root": root,
        }
    finally:
        app.dependency_overrides.clear()
        reset_settings()


def _expected_checkpoint(rig: dict[str, Any], published: Any) -> dict[str, Any]:
    return weights_identity.identity_for_checkpoint(published.directory)


class TestTheRoutes:
    def test_checkpoint(self, rig: dict[str, Any]) -> None:
        """M2: drop ``weights_identity`` from ``_manifest_response`` and this goes red."""
        body = rig["client"].get("/api/v1/runs/run-base/checkpoints/10").json()
        assert body["weights_identity"] == _expected_checkpoint(rig, rig["base"])
        assert body["weights_identity"]["weights_sha256"] == body["manifest"]["weights_sha256"]

    def test_merged_checkpoint(self, rig: dict[str, Any]) -> None:
        body = rig["client"].get("/api/v1/runs/run-merged/checkpoints/900").json()
        assert body["weights_identity"]["origin"] == "merge"
        assert body["weights_identity"] == _expected_checkpoint(rig, rig["merged"])

    def test_adapter(self, rig: dict[str, Any]) -> None:
        name = rig["adapter"]["name"]
        body = rig["client"].get(f"/api/v1/adapters/{name}").json()
        assert body["weights_identity"] == weights_identity.identity_from_adapter_manifest(
            rig["adapter"]
        )
        assert body["weights_identity"]["weights_sha256"] == rig["adapter"]["weights_sha256"]

    def test_merges(self, rig: dict[str, Any]) -> None:
        rows = rig["client"].get("/api/v1/merges").json()["merges"]
        assert len(rows) == 1
        assert rows[0]["result_weights_identity"] == _expected_checkpoint(rig, rig["merged"])
        assert rows[0]["result_weights_identity_unreadable"] is None

    def test_attached_run(self, rig: dict[str, Any]) -> None:
        body = rig["client"].get(f"/api/v1/runs/{ATTACHED}").json()
        identity = body["weights_identity"]
        assert identity == weights_identity.identity_for_attached(STATUS)
        assert identity["commits_since_load"] == 4
        assert identity["weights_sha256"] is None

    def test_a_run_that_is_not_attached_answers_null(self, rig: dict[str, Any]) -> None:
        from tests.support.jobs import insert_run

        with support.session_for(rig["engine"]) as session:
            insert_run(session, "run-load")
            session.commit()
        assert rig["client"].get("/api/v1/runs/run-load").json()["weights_identity"] is None

    def test_value_is_the_manifests(self, rig: dict[str, Any]) -> None:
        """M1: an index row whose ``weights_sha256`` disagrees with its manifest. The served
        identity is the manifest's, never the row's (ADR-004)."""
        name = rig["base"].name
        with support.session_for(rig["engine"]) as session:
            row = session.get(Checkpoint, name)
            assert row is not None
            row.weights_sha256 = "f" * 64
            session.commit()
        body = rig["client"].get("/api/v1/runs/run-base/checkpoints/10").json()
        assert body["weights_identity"]["weights_sha256"] == rig["base"].manifest["weights_sha256"]
        assert body["weights_identity"]["weights_sha256"] != "f" * 64

    def test_a_deleted_merge_result_says_why_it_is_null(self, rig: dict[str, Any]) -> None:
        import shutil

        shutil.rmtree(rig["merged"].directory)
        row = rig["client"].get("/api/v1/merges").json()["merges"][0]
        assert row["result_weights_identity"] is None
        assert row["result_weights_identity_unreadable"] == "checkpoint_not_found"


class TestThroughTheLiveMcpRegistry:
    def test_forge_get_checkpoint(self, rig: dict[str, Any]) -> None:
        answer, seen = live_mcp.call(
            rig["app"], "forge_get_checkpoint", {"run_id": "run-base", "step": 10}
        )
        assert seen == ["GET /api/v1/runs/run-base/checkpoints/10"]
        assert answer["weights_identity"] == _expected_checkpoint(rig, rig["base"])

    def test_forge_get_adapter(self, rig: dict[str, Any]) -> None:
        name = rig["adapter"]["name"]
        answer, seen = live_mcp.call(rig["app"], "forge_get_adapter", {"name": name})
        assert seen == [f"GET /api/v1/adapters/{name}"]
        assert answer["weights_identity"] == weights_identity.identity_from_adapter_manifest(
            rig["adapter"]
        )

    def test_forge_list_merges(self, rig: dict[str, Any]) -> None:
        answer, seen = live_mcp.call(rig["app"], "forge_list_merges", {})
        assert seen == ["GET /api/v1/merges"]
        assert answer["merges"][0]["result_weights_identity"] == _expected_checkpoint(
            rig, rig["merged"]
        )

    def test_forge_get_run(self, rig: dict[str, Any]) -> None:
        answer, seen = live_mcp.call(rig["app"], "forge_get_run", {"run_id": ATTACHED})
        assert seen == [f"GET /api/v1/runs/{ATTACHED}"]
        assert answer["weights_identity"] == weights_identity.identity_for_attached(STATUS)
