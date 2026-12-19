"""The answer models of feature 024, the stale-lens rule (ENH-016, MIFORGE-JSPACE-001 item (a)).

Documentation only (ADR-029, MF9): the routes return dicts, and these models say what the
published answer contract declares about them. The weights identity's source of truth is the
vendored cases file ``docs/schemas/model-weights-identity-cases.json`` and the serializer
``services/weights_identity.py`` (IC-1), never this module.
"""

from typing import Literal

from pydantic import BaseModel, Field

from .answers_common import NextStep

__all__ = [
    "JlensImpactAnswer",
    "JlensImpactProfile",
    "JlensImpactWatchlist",
    "WeightsIdentity",
    "WeightsIdentityBase",
]


class WeightsIdentityBase(BaseModel):
    """What an adapter's weights (or an attached run's commits) apply to
    (``services/weights_identity.py``)."""

    repo_id: str
    revision: str | None
    manifest_sha256: str | None


class WeightsIdentity(BaseModel):
    """What names one exact parameter set, in the identity cases' names
    (``services/weights_identity.py``; ``docs/schemas/model-weights-identity-cases.json``).
    Every null field names its reason in ``unrecorded``; nothing is defaulted."""

    repo_id: str
    revision: str | None
    quantization: str | None
    dtype: str | None
    origin: str = Field(
        description="checkpoint, merge, adapter, or miserver_resident (an attached run)."
    )
    weights_sha256: str | None = Field(
        description="From the artifact's manifest; null for an attached run (counted, not hashed)."
    )
    base: WeightsIdentityBase | None
    commits_since_load: int | None = Field(
        description="0 for an artifact on disk; miServer's count since load for an attached run."
    )
    unrecorded: dict[str, str] = Field(description="Why each null field is null, by field name.")


class JlensImpactWatchlist(BaseModel):
    """An armed miServer watchlist whose lens is checked against the served weights."""

    id: str | None
    name: str | None
    lens_slug: str | None
    lens_sha256: str | None


class JlensImpactProfile(BaseModel):
    """An active miServer J-Lens intervention profile."""

    id: str | None
    name: str | None
    primitive: str | None
    lens_slug: str | None
    lens_sha256: str | None


class JlensImpactAnswer(BaseModel):
    """``GET /api/v1/jlens/impact`` and the ``jlens_impact`` block of an attach approval's summary
    (``services/jlens_impact.py``): what will be marked stale in miServer when the first changed
    weight is served. Ids, names and lens digests only; never says a lens is fresh."""

    state: Literal["known", "unknown"]
    reason: str | None = Field(
        description="Why unknown: miserver_not_configured, miserver_unreachable, "
        "miserver_refused[:<code>], miserver_contract_invalid or "
        "miserver_jlens_status_incomplete; null when known."
    )
    watchlists: list[JlensImpactWatchlist] | None = Field(description="Armed; null when unknown.")
    profiles: list[JlensImpactProfile] | None = Field(description="Active; null when unknown.")
    observed_at: str
    sentence: str
    next_steps: list[NextStep]
