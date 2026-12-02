"""Feature 023 (ENH-015 FR-5; contract case ``unused-registration-pruned``): the prune of MCP
client registrations that never connected, and of dead codes and tokens.

The beat entry ``mcp-auth-prune`` in :mod:`workers.celery_app` is the task's only production
caller; ``tests/unit/test_mcp_auth_prune_wiring.py`` asserts the task in the live registry, its
route, its beat entry, and that it calls :func:`services.mcp_auth.service.prune` once with a
session and returns what it deleted.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from core.logging import configure_logging
from core.runtime_settings import effective_settings
from workers.celery_app import QUEUE_MAINTENANCE, TASK_MCP_AUTH_PRUNE, celery_app


def run_prune(session_scope: Callable[[], AbstractContextManager[Any]]) -> dict[str, Any]:
    """One prune in its own session: the entry point the task and the conformance harness run."""
    from services.mcp_auth import service

    with session_scope() as session:
        result: dict[str, Any] = service.prune(session)
    return result


@celery_app.task(name=TASK_MCP_AUTH_PRUNE, queue=QUEUE_MAINTENANCE)  # type: ignore[untyped-decorator]
def mcp_auth_prune() -> dict[str, Any]:
    """Delete never-approved registrations older than 24 hours and what hung off them."""
    from workers.run_record import default_session_scope

    configure_logging(effective_settings().log_level)
    return run_prune(default_session_scope)
