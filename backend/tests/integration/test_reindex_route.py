"""``POST /reindex`` (2026-12-24, defect 2): reachable, gated for an agent, refused over an
unmounted root, and answering what it indexed and refused.

Driven through the mounted app (``create_app``), so deleting the router's include line turns the
operator test red (404), and deleting ``requires_approval_when_agent`` turns the agent test red
(the rebuild would run at once).
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
import sqlalchemy as sa

from tests.support.approval_world import AGENT, World

NOW = dt.datetime(2026, 12, 24, 5, 0, tzinfo=dt.UTC)


def _stale_checkpoint(w: World) -> None:
    """An index row with no artifact on disk: a reindex must drop it."""
    with w.engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO mf_checkpoints (name, run_id, step, domain, domain_state, "
                "signal_source, parent, base_model, weights_sha256, manifest_sha256, path, "
                "created_at) VALUES ('m:gone:step-1', 'gone', 1, NULL, 'asserted_null', "
                "'corpus', NULL, 'm', :h, :h, '/nowhere', :t)"
            ),
            {"h": "a" * 64, "t": NOW},
        )


def _root(w: World) -> Any:
    root = w.root / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _unmount(w: World) -> None:
    """The app's startup check creates the root; an unmounted volume is simply not there."""
    import shutil

    shutil.rmtree(w.root / "checkpoints", ignore_errors=True)


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    from api.v1.endpoints import reindex as endpoint
    from services import reindex as service

    calls: list[int] = []

    def counted(session: Any) -> dict[str, Any]:
        calls.append(1)
        return service.run_reindex(session)

    monkeypatch.setattr(endpoint, "run_reindex", counted)
    return calls


def test_the_operators_reindex_replaces_the_index_and_answers_what_it_did(world: World) -> None:
    _root(world)
    _stale_checkpoint(world)
    response = world.client.post("/api/v1/reindex")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["root"] == str(world.root / "checkpoints")
    assert body["indexed"]["checkpoints"] == 0 and body["indexed"]["adapters"] == 0
    assert set(body["indexed"]) >= {"steps", "batches", "scores", "packs", "parts"}
    assert isinstance(body["refused"], list) and isinstance(body["anomalies"], list)
    assert world.count("mf_checkpoints") == 0


def test_an_unmounted_root_is_refused_and_the_index_is_kept(world: World) -> None:
    _unmount(world)
    _stale_checkpoint(world)
    response = world.client.post("/api/v1/reindex")
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "checkpoint_root_absent"
    assert world.count("mf_checkpoints") == 1


def test_an_agents_reindex_waits_and_runs_once_when_approved(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy(monkeypatch)
    _root(world)
    _stale_checkpoint(world)
    pending = world.client.post("/api/v1/reindex", headers=AGENT)
    assert pending.status_code == 202, pending.text
    body = pending.json()
    assert body["status"] == "pending" and body["action"] == "reindex", body
    assert body["summary"]["route"] == "POST /api/v1/reindex"
    assert calls == [] and world.count("mf_checkpoints") == 1

    decided = world.client.post(f"/api/v1/approvals/{body['approval_id']}/approve")
    assert decided.status_code == 200, decided.text
    assert decided.json()["status"] == "executed", decided.json().get("error")
    assert calls == [1] and world.count("mf_checkpoints") == 0
    again = world.client.post(f"/api/v1/approvals/{body['approval_id']}/approve")
    assert again.status_code >= 400 and calls == [1], "an approval runs once"


def test_an_agents_reindex_over_an_unmounted_root_files_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy(monkeypatch)
    _unmount(world)
    response = world.client.post("/api/v1/reindex", headers=AGENT)
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "checkpoint_root_absent"
    assert world.approvals() == [] and calls == []


# ── review findings 1-2 (2026-12-24): every root, and never beside live work ──────────────


def _run(w: World, status: str) -> None:
    from tests.support.db import session_for
    from tests.support.jobs import insert_run

    with session_for(w.engine) as session:
        insert_run(session, f"run-{status}", status=status)


@pytest.fixture
def no_busy_workers(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The workers' busy reports, faked at the one reader (no Redis in these tests)."""
    from core import worker_memory

    busy: list[dict[str, Any]] = []
    monkeypatch.setattr(worker_memory, "busy_tasks", lambda **_: list(busy))
    return busy


def test_an_unmounted_run_log_root_is_refused_and_nothing_is_deleted(
    world: World, no_busy_workers: list[dict[str, Any]]
) -> None:
    import shutil

    _root(world)
    _run(world, "completed")
    _stale_checkpoint(world)
    shutil.rmtree(world.root / "state" / "runs", ignore_errors=True)
    for headers in ({}, AGENT):
        response = world.client.post("/api/v1/reindex", headers=headers)
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "run_log_root_absent"
    assert world.count("mf_checkpoints") == 1 and world.approvals() == []


@pytest.mark.parametrize("status", ["pending", "running"])
def test_a_live_run_refuses_runs_active_on_both_paths(
    world: World, no_busy_workers: list[dict[str, Any]], status: str
) -> None:
    _root(world)
    (world.root / "state" / "runs").mkdir(parents=True, exist_ok=True)
    _run(world, status)
    _stale_checkpoint(world)
    operator = world.client.post("/api/v1/reindex")
    assert operator.status_code == 409, operator.text
    assert operator.json()["error"]["code"] == "runs_active"
    assert f"run-{status}" in operator.json()["error"]["message"]
    agent = world.client.post("/api/v1/reindex", headers=AGENT)
    assert agent.status_code == 409, agent.text
    assert agent.json()["error"]["code"] == "runs_active"
    assert world.count("mf_checkpoints") == 1 and world.approvals() == []


@pytest.mark.parametrize(
    "task",
    [
        "miforge.train.save_base_checkpoint",
        "miforge.train.merge_adapter",
        "miforge.fold.write",
        "miforge.train.run_step_loop",
    ],
)
def test_a_running_save_merge_or_fold_refuses_runs_active(
    world: World, no_busy_workers: list[dict[str, Any]], task: str
) -> None:
    _root(world)
    _stale_checkpoint(world)
    no_busy_workers.append({"reporter": "train@pod-1", "task": task})
    for headers in ({}, AGENT):
        response = world.client.post("/api/v1/reindex", headers=headers)
        assert response.status_code == 409, response.text
        error = response.json()["error"]
        assert error["code"] == "runs_active" and f"{task} on train@pod-1" in error["message"]
    assert world.count("mf_checkpoints") == 1 and world.approvals() == []


def test_a_busy_task_that_writes_no_index_does_not_block(
    world: World, no_busy_workers: list[dict[str, Any]]
) -> None:
    _root(world)
    no_busy_workers.append({"reporter": "beat@pod-1", "task": "miforge.chain.sweep"})
    assert world.client.post("/api/v1/reindex").status_code == 200


def test_the_index_writing_task_names_are_the_task_modules_own() -> None:
    from core import worker_memory
    from training.tasks import TASK_RUN_STEP_LOOP
    from workers.fold_tasks import TASK_FOLD
    from workers.merge_tasks import TASK_MERGE_ADAPTER
    from workers.save_base_tasks import TASK_SAVE_BASE

    assert worker_memory.INDEX_WRITING_TASKS == {
        TASK_RUN_STEP_LOOP,
        TASK_FOLD,
        TASK_MERGE_ADAPTER,
        TASK_SAVE_BASE,
    }
