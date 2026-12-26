"""The fold routes' service (feature 026, FTASKS 5.3; FTDD section 5): the plan, the request's
preflight, the enqueue, and the reads of ``mf_folds``.

The plan reads every fact through the same production reads the task uses
(:class:`workers.fold_tasks._Reads`: the gate only from miWorkbench, IC-2), runs
:func:`training.runtypes.fold.plan`, and then, for a profile whose directions come from the lens,
fetches the lens and checks its SHA-256 against the profile's (D-026-F2) - so a plan that says
``foldable`` has already proven the lens the fold would read is the lens the profile serves.

The request body is closed (``extra="forbid"``, M2): a body can name the base, the lens, the record
and the profile, never a gate decision or an override (D22); the gate is read, never claimed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.errors import Refusal, refuse
from training.runtypes.tables import FOLDS

#: The list route's bound, as ``GET /merges``.
LIST_LIMIT_MAX = 500


class FoldRequest(BaseModel):
    """What a fold is asked for. Nothing else is accepted: no gate, no override (D22, M2)."""

    model_config = ConfigDict(extra="forbid")

    #: The base: a checkpoint by name, OR a pack version (D-026-P1), never both.
    base_checkpoint: str | None = Field(default=None, min_length=1, max_length=512)
    pack_id: str | None = Field(default=None, min_length=1, max_length=64)
    lens_slug: str = Field(min_length=1, max_length=255)
    intervention_record_id: str = Field(min_length=1, max_length=128)
    profile_id: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _one_base(self) -> FoldRequest:
        if (self.base_checkpoint is None) == (self.pack_id is None):
            raise ValueError(
                "name the base checkpoint or a pack version (pack_id), one of the two: a pack "
                "fold's base is resolved from the pack, never also given"
            )
        return self


def reads() -> Any:
    """The production reads (a module-level name, so a test replaces this one seam)."""
    from workers.fold_tasks import _Reads

    return _Reads()


#: The Hub download the lens check uses; ``None`` is the production download.
lens_download: Callable[[Any], Path] | None = None


def _lens_check(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """D-026-F2 at plan time: fetch the lens the profile names and verify its SHA-256.

    Only a ``jacobian_pullback`` profile reads the lens matrix; any other basis is reported as
    ``not_needed`` (the task does not fetch it either)."""
    from training.runtypes import fold_lens

    profile = inputs["profile"]
    if profile.get("direction_basis") != "jacobian_pullback":
        return _lens("not_needed")
    from workers.fold_tasks import reads_publications

    location = fold_lens.lens_location(
        reads_publications(inputs), profile.get("lens_sha256"), inputs["slug"]
    )
    path = fold_lens.fetch_lens(profile, location, download=lens_download)
    return _lens(
        "verified",
        repo_id=location.repo_id,
        filename=location.filename,
        revision=location.revision,
        sha256=fold_lens.file_sha256(path),
    )


def _lens(state: str, **values: Any) -> dict[str, Any]:
    """The lens block with every key present (the answer contract requires each, MF10)."""
    keys = ("code", "repo_id", "filename", "revision", "sha256")
    return {"state": state, **{k: values.get(k) for k in keys}}


def plan(session: Any, request: FoldRequest) -> dict[str, Any]:
    """Every check (IC-1), read now, with the lens verified. Never writes."""
    from training.runtypes import fold as fold_module
    from workers.fold_tasks import read_inputs

    inputs = read_inputs(session, request.model_dump(), reads=reads(), root=None)
    planned = fold_module.plan(
        gate=inputs["gate"],
        record=inputs["record"],
        record_lens_sha256=inputs["record_lens_sha256"],
        profile=inputs["profile"],
        identity_comparison=inputs["identity"],
        facts=inputs["facts"],
    )
    answer = planned.as_dict()
    try:
        lens = _lens_check(inputs)
    except Refusal as exc:
        lens = _lens("refused", code=exc.code)
        answer["refusals"].append(
            {"code": exc.code, "message": exc.message, "details": dict(exc.details or {})}
        )
        answer["foldable"] = False
    answer["lens"] = lens
    answer["request"] = request.model_dump()
    answer["base_checkpoint"] = inputs["base_name"]
    answer["pack_id"] = request.pack_id
    answer["base_weights_sha256"] = inputs["base_weights_sha256"]
    return answer


def preflight(session: Any, request: FoldRequest) -> dict[str, Any]:
    """The request's validator: the plan, refused by its first refusal's code when not foldable."""
    planned = plan(session, request)
    if not planned["foldable"]:
        first = planned["refusals"][0]
        raise refuse(first["code"], first["message"], refusals=planned["refusals"])
    return planned


def new_fold_id() -> str:
    from workers.fold_tasks import new_fold_id as make

    return make()


def enqueue_fold(body: dict[str, Any]) -> Any:
    """Send the fold to its queue (a module-level name, so a test counts the call)."""
    from workers.fold_tasks import fold_intervention

    return fold_intervention.delay(body)


def listing(
    session: Any, *, limit: int = 50, role: str | None = None, pack_id: str | None = None
) -> list[dict[str, Any]]:
    query = sa.select(FOLDS).order_by(FOLDS.c.created_at.desc(), FOLDS.c.id.desc())
    if role is not None:
        query = query.where(FOLDS.c.role == role)
    if pack_id is not None:
        query = query.where(FOLDS.c.pack_id == pack_id)
    return [_row(r._mapping) for r in session.execute(query.limit(limit)).all()]


def read(session: Any, fold_id: str) -> dict[str, Any]:
    row = session.execute(sa.select(FOLDS).where(FOLDS.c.id == fold_id)).first()
    if row is None:
        raise refuse("fold_not_found", f"No fold {fold_id!r} is recorded.", fold_id=fold_id)
    answer = _row(row._mapping)
    control = session.execute(
        sa.select(FOLDS.c.id, FOLDS.c.checkpoint_name).where(FOLDS.c.control_of == fold_id)
    ).first()
    answer["control"] = (
        {"id": control.id, "checkpoint_name": control.checkpoint_name} if control else None
    )
    from services.folds import equivalence

    answer["phases"] = equivalence.phase_states(equivalence.load_session(fold_id))
    report = equivalence.read_report(fold_id)
    answer["report"] = (
        {**report, "report_sha256": answer.get("report_sha256")} if report is not None else None
    )
    return answer


class PhasePrompt(BaseModel):
    """One minimal-pair prompt: its text and the token ids its next token is compared over."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=20_000)
    token_ids: list[int] = Field(min_length=1, max_length=20)


class PhaseRequest(BaseModel):
    """A phase's body. Only the first ``floor`` scoring carries the prompt set (it fixes it)."""

    model_config = ConfigDict(extra="forbid")

    dataset_version_id: str | None = Field(default=None, max_length=128)
    prompts: list[PhasePrompt] | None = Field(default=None, max_length=1000)


def run_phase(session: Any, fold_id: str, phase: str, body: PhaseRequest | None) -> dict[str, Any]:
    """FTASKS 4.1: read the inference server's state, refuse or score, conclude at the end."""
    from services.folds import equivalence

    return equivalence.run_phase(
        session, fold_id, phase, body.model_dump() if body is not None else None
    )


def _row(mapping: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(mapping)
    for key in ("created_at", "updated_at"):
        value = out.get(key)
        isoformat = getattr(value, "isoformat", None)
        out[key] = isoformat() if callable(isoformat) else value
    return out


__all__ = [
    "FoldRequest",
    "PhaseRequest",
    "enqueue_fold",
    "listing",
    "plan",
    "preflight",
    "read",
    "run_phase",
]
