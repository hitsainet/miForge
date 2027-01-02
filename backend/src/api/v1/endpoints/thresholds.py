"""``GET /api/v1/thresholds`` - the threshold register with its sources (FR-028.20).

FTDD 028 section 5: every value that gates a result, or looks like a gate and is not one, with its
unit, where it lives, what it gates and its source. CPU only, read-only, no approval. The register
is :data:`core.thresholds.REGISTER`; this route only serves it.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from core import thresholds
from schemas.answers_settings import ThresholdsAnswer

router = APIRouter(prefix="/thresholds", tags=["settings"])


@router.get(
    "",
    summary="Every threshold and convention, with its value and source",
    responses={200: {"model": ThresholdsAnswer}},
)
def list_thresholds() -> dict[str, Any]:
    """The whole register, in register order."""
    return {"items": thresholds.register_items()}
