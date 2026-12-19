"""What will go stale: ``jlens_impact`` on every decision that commits into served weights
(024 FR-024.9; FTDD §6.3; PD-024-1).

:func:`impact` reads miServer's J-Lens status once (:func:`clients.miserver.jlens_status`, its only
caller) and answers the armed watchlists and active intervention profiles whose lens was fitted on
the weights miServer serves now. It copies ids, names, the lens slug and SHA-256 and a profile's
primitive, and nothing else: no threshold, direction or prompt text (:data:`PUBLIC_KEYS`, pinned by
``test_jlens_impact_shape.py``). It never says a lens is fresh: miForge never clears a lens and
sends no announcement; staleness is enforced where the lens is used (D16).

``state: "unknown"`` (with ``reason``) when miServer is unset, unreachable, refuses, answers
outside its published shape, or answers without its watchlists or profiles list. That is a value,
never an error: the approval is still filed. Only the client's named refusals are caught, so a
programming error still raises.

**miServer's field names** (miServer 046 FR-046.24, 047 ``watchlists``, 048 ``profiles``) are read
in :func:`_public` alone, and ``tests/contract/test_miserver_jlens_contract.py`` fails on any of
them the vendored ``miserver-answers-v1.json`` does not declare.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from clients import miserver
from services.next_step import next_for

log = logging.getLogger("miforge.jlens_impact")

#: The answer's keys, exactly. A new key (``fresh``, a threshold, a prompt) is a review.
PUBLIC_KEYS = frozenset(
    {"state", "reason", "watchlists", "profiles", "observed_at", "sentence", "next_steps"}
)
WATCHLIST_KEYS = frozenset({"id", "name", "lens_slug", "lens_sha256"})
PROFILE_KEYS = frozenset({"id", "name", "primitive", "lens_slug", "lens_sha256"})

NEXT_WHY = "What to check in miServer and miWorkbench before you report a lens result after this."
KNOWN_SENTENCE = "These will be marked stale when the first changed weight is served."
UNKNOWN_SENTENCE = (
    "miForge could not read miServer's J-Lens state: {reason}. Staleness is still enforced in "
    "miServer and miWorkbench."
)
#: The client's refusals that read as ``unknown``; any other exception is a defect and raises.
UNKNOWN_CODES = frozenset({miserver.UNREACHABLE, miserver.REFUSED, miserver.CONTRACT_INVALID})
#: miServer answered, but without the list of watchlists or of profiles (its contract may declare
#: them optional, e.g. before 047 or 048). An absent list is not an empty one: reading it as
#: ``known`` with nothing armed would tell the operator nothing goes stale (024 review, F3).
INCOMPLETE = "miserver_jlens_status_incomplete"

#: miServer's field names, pinned to the vendored contract (see the module docstring).
MISERVER_FIELDS = {
    "lens": ("lens_id", "slug", "lens_sha256"),
    "watchlist": ("watchlist_id", "name", "armed", "lens_id"),
    "profile": ("profile_id", "name", "active", "primitive", "lens_id"),
}


def impact(*, transport: Any = None) -> dict[str, Any]:
    """The ``jlens_impact`` block, read now."""
    from core.errors import Refusal

    observed_at = datetime.now(UTC).isoformat()
    try:
        status = miserver.jlens_status(transport=transport)
    except Refusal as refusal:
        if refusal.code not in UNKNOWN_CODES:
            raise
        reason = refusal.code
        code = (refusal.details or {}).get("miserver_code")
        if refusal.code == miserver.REFUSED and code:
            reason = f"{miserver.REFUSED}:{code}"
        return _unknown(reason, observed_at)
    if status is None:
        return _unknown(miserver.NOT_CONFIGURED, observed_at)
    if not isinstance(status.get("watchlists"), list) or not isinstance(
        status.get("profiles"), list
    ):
        return _unknown(INCOMPLETE, observed_at)
    watchlists, profiles = _public(status)
    next_steps: list[dict[str, Any]] = []
    if watchlists or profiles:
        # miForge names only forge_* tools (``services/next_step.py``); the FTDD's
        # ``miserver_list_watchlists`` is a sibling's tool, so the howto topic points to it.
        next_steps.append(next_for("forge_howto", {"topic": "jlens"}, NEXT_WHY))
    return {
        "state": "known",
        "reason": None,
        "watchlists": watchlists,
        "profiles": profiles,
        "observed_at": observed_at,
        "sentence": KNOWN_SENTENCE,
        "next_steps": next_steps,
    }


def _unknown(reason: str, observed_at: str) -> dict[str, Any]:
    log.info("jlens impact unknown", extra={"code": "jlens_impact_unknown", "reason": reason})
    return {
        "state": "unknown",
        "reason": reason,
        "watchlists": None,
        "profiles": None,
        "observed_at": observed_at,
        "sentence": UNKNOWN_SENTENCE.format(reason=reason),
        "next_steps": [],
    }


def _public(status: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The armed watchlists and active profiles, each joined to its lens's slug and SHA-256."""
    lenses = {
        lens.get("lens_id"): lens for lens in status.get("lenses") or () if isinstance(lens, dict)
    }

    def lens_of(row: dict[str, Any]) -> dict[str, Any]:
        lens = lenses.get(row.get("lens_id")) or {}
        return {"lens_slug": lens.get("slug"), "lens_sha256": lens.get("lens_sha256")}

    watchlists = [
        {"id": row.get("watchlist_id"), "name": row.get("name"), **lens_of(row)}
        for row in status.get("watchlists") or ()
        if isinstance(row, dict) and row.get("armed") is True
    ]
    profiles = [
        {
            "id": row.get("profile_id"),
            "name": row.get("name"),
            "primitive": row.get("primitive"),
            **lens_of(row),
        }
        for row in status.get("profiles") or ()
        if isinstance(row, dict) and row.get("active") is True
    ]
    return watchlists, profiles
