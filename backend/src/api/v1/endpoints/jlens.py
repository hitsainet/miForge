"""``GET /api/v1/jlens/impact``: what will go stale if served weights change (024 FR-024.9).

Read-only and never gated: the attach screens read it before the operator presses the button, and
an agent reads it through ``forge_jlens_impact``. The same block is in every attach approval's
summary (``services/approval_gates.py``). An unread miServer is ``state: unknown``, never an error.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from schemas.answers_jlens import JlensImpactAnswer
from services import jlens_impact

router = APIRouter(prefix="/jlens", tags=["jlens"])


@router.get(
    "/impact",
    summary="The armed J-Lens watchlists and active profiles an attach would make stale",
    responses={200: {"model": JlensImpactAnswer}},
)
def read_impact() -> dict[str, Any]:
    return jlens_impact.impact()
