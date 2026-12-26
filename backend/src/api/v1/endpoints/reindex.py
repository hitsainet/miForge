"""``POST /reindex``: rebuild miForge's whole index from disk  (2026-12-24, defect 2).

``services.reindex.reindex`` is ADR-004's recovery path, and until this route nothing in
production called it. It is **destructive**: every ``mf_checkpoints`` and ``mf_adapters`` row is
deleted and re-read from its manifest, so a row with no artifact on disk does not come back.

**Gated** like the other destructive actions: an agent's call (``forge_reindex``) answers ``202``
with a pending ``reindex`` approval and changes nothing; approved, the server runs it once. The
operator's own call runs at once. Refused (409) before anything is filed or deleted when a root
the rebuild reads is not mounted - ``checkpoint_root_absent``, ``run_log_root_absent``,
``parts_root_absent`` - because the rebuild would then empty that index, and ``runs_active`` while
a run is pending or running or a save-base, merge or fold is in progress (both paths: the
agent's validate step and the operator's call, ``services.reindex.preflight_reindex``).

Its own module and its own include line, so deleting that line removes exactly this route -
which ``test_reindex_route.py`` asserts.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from api.agent_origin import requires_approval_when_agent
from api.deps import SessionDep
from schemas.answers_checkpoints import ReindexAnswer
from schemas.answers_common import gated_responses
from services import approval_gates
from services.reindex import run_reindex

router = APIRouter(tags=["checkpoints"])


@router.post(
    "/reindex",
    summary="Rebuild the checkpoint, adapter and run-log index from disk",
    responses={200: {"model": ReindexAnswer}, **gated_responses()},
)
@requires_approval_when_agent(
    "reindex",
    validate=approval_gates.validate_reindex,
    summary=approval_gates.summarise_reindex,
)
def reindex_all(session: SessionDep) -> dict[str, Any]:
    """Replace the index with what the manifests and run logs on disk say; answer what was
    indexed, refused and recorded with an anomaly."""
    return run_reindex(session)
