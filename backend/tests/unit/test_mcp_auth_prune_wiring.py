"""The MCP client prune is reachable in production (feature 023; ENH-015 FR-5): the task is in the
LIVE Celery registry, routes to ``maintenance``, is on the beat schedule, and calls the service's
``prune`` exactly once with a session, returning what it deleted."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest


def test_the_task_is_registered_routed_and_scheduled() -> None:
    from workers.celery_app import (
        MCP_AUTH_PRUNE_SCHEDULE,
        QUEUE_MAINTENANCE,
        TASK_MCP_AUTH_PRUNE,
        TASK_MODULES,
        celery_app,
        queue_for,
    )

    celery_app.loader.import_default_modules()
    assert "workers.mcp_auth_tasks" in TASK_MODULES
    assert TASK_MCP_AUTH_PRUNE in celery_app.tasks
    assert queue_for(TASK_MCP_AUTH_PRUNE) == QUEUE_MAINTENANCE
    entries = [
        e for e in celery_app.conf.beat_schedule.values() if e["task"] == TASK_MCP_AUTH_PRUNE
    ]
    assert len(entries) == 1 and entries[0]["schedule"] == MCP_AUTH_PRUNE_SCHEDULE


def test_the_task_calls_prune_once_with_a_session(monkeypatch: pytest.MonkeyPatch) -> None:
    from services.mcp_auth import service
    from workers import mcp_auth_tasks, run_record

    calls: list[Any] = []
    marker = object()

    def prune(session: Any) -> dict[str, Any]:
        calls.append(session)
        return {"clients": ["mfg_cl_x"], "codes": 2, "tokens": 3}

    @contextmanager
    def scope() -> Any:
        yield marker

    monkeypatch.setattr(service, "prune", prune)
    monkeypatch.setattr(run_record, "default_session_scope", scope)
    assert mcp_auth_tasks.mcp_auth_prune.run() == {"clients": ["mfg_cl_x"], "codes": 2, "tokens": 3}
    assert calls == [marker]
