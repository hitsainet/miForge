"""Answer shapes for feature 026's fold routes (``api/v1/endpoints/folds.py``; FTDD section 5)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from schemas.answers_common import free_form


class FoldRefusalEntry(BaseModel):
    """One reason a fold is refused: a code, a sentence, the facts behind it."""

    code: str
    message: str
    details: dict[str, Any] = free_form("the facts behind the refusal, keyed by the refusing check")


class FoldEquivalenceStep(BaseModel):
    """One phase of the equivalence session a written fold must pass, and the miServer state."""

    phase: str
    needs: str
    action: str


class FoldLensCheck(BaseModel):
    """D-026-F2 at plan time: ``verified`` (fetched, SHA-256 is the profile's), ``refused`` (with
    the code), or ``not_needed`` (the profile's directions do not read the lens matrix)."""

    state: Literal["verified", "refused", "not_needed"]
    code: str | None = None
    repo_id: str | None = None
    filename: str | None = None
    revision: str | None = None
    sha256: str | None = None


class FoldRequestBody(BaseModel):
    base_checkpoint: str | None
    pack_id: str | None
    lens_slug: str
    intervention_record_id: str
    profile_id: str


class FoldPlanFoldPlanAnswer(BaseModel):
    """``POST /folds/plan``: every check, read now. ``foldable`` only with no refusal."""

    foldable: bool
    refusals: list[FoldRefusalEntry]
    conditions: list[str]
    scope: dict[str, Any] | None = free_form("the planned scope (Scope.as_dict: kind and layers)")
    positions: Any
    primitive: str | None
    facts: dict[str, Any] = free_form("what the base's own files say (ModelFacts), for the plan")
    equivalence_plan: list[FoldEquivalenceStep]
    lens: FoldLensCheck
    request: FoldRequestBody
    base_checkpoint: str
    base_weights_sha256: str
    #: D-026-P1: the pack version the base was resolved through; null for a checkpoint fold.
    pack_id: str | None


class FoldRequestFoldAnswer(BaseModel):
    """``POST /folds``: the fold is queued (the operator's call, or an approved agent's)."""

    status: Literal["accepted"]
    fold_id: str
    task_id: str | None
    equivalence: Literal["unproven"]


class FoldRecord(BaseModel):
    """One ``mf_folds`` row."""

    id: str
    checkpoint_name: str | None
    base_checkpoint_name: str
    base_weights_sha256: str
    intervention_record_id: str
    profile_id: str
    profile_sha256: str
    lens_sha256: str
    gate_decision: str
    gate_record_digest: str
    primitive: str
    layer_scope: dict[str, Any] = free_form("the folded scope as recorded (Scope.as_dict)")
    patch_digest: str | None
    role: Literal["fold", "control"]
    control_of: str | None
    outcome: Literal["written", "refused", "interrupted"]
    refusal_code: str | None
    equivalence: Literal["unproven", "proven", "failed"]
    report_sha256: str | None
    pack_id: str | None
    created_at: str | None
    updated_at: str | None


class FoldListFoldsAnswer(BaseModel):
    """``GET /folds``: newest first, bounded at 500."""

    folds: list[FoldRecord]
    count: int


class FoldControlRef(BaseModel):
    id: str
    checkpoint_name: str | None


class FoldPhaseState(BaseModel):
    """One phase of a fold's equivalence session: ``done`` or ``pending`` (the floor counts its
    two scorings)."""

    phase: str
    state: Literal["done", "pending"]
    scorings: int


class FoldReport(BaseModel):
    """``fold_report.json`` (FR-026.12, .13): the measured floor, the tolerance (10 x the floor),
    per-prompt agreement and greedy identity, non-vacuity, and the folded control's figures."""

    fold_id: str
    verdict: Literal["proven", "failed"]
    noise_floor: float
    floor_scorings_sha256: list[str]
    tolerance: float
    tolerance_multiple: float
    minimum_tolerance: float | None = Field(
        default=None,
        description=(
            "The float-noise minimum tolerance (D-026-T1): 1e-6 x the largest reference "
            "log-probability magnitude, never below 1e-6. Absent on reports written before it."
        ),
    )
    minimum_tolerance_applied: bool | None = Field(
        default=None,
        description="True when the minimum, not tolerance_multiple x the floor, set the tolerance.",
    )
    non_vacuity: float
    non_vacuity_multiple: float
    non_vacuous: bool
    within_tolerance: bool
    greedy_identical: bool
    fold_effect: float
    control: dict[str, float]
    control_excess: float
    k: int
    positions: int
    prompts: list[dict[str, Any]] = free_form("each prompt's agreement (PromptAgreement.as_dict)")
    phases: list[dict[str, Any]] = free_form("each phase's record, as the session file holds it")
    dataset_version_id: str | None
    report_sha256: str | None = None


class FoldReadFoldAnswer(FoldRecord):
    """``GET /folds/{fold_id}``: the row, its control's name (``null`` for a control row), the
    equivalence session's phase states and the report once concluded."""

    control: FoldControlRef | None
    phases: list[FoldPhaseState]
    report: FoldReport | None


class FoldEquivalencePhaseAnswer(BaseModel):
    """``POST /folds/{fold_id}/phases/{phase}``: the state read, the scoring's digest, every
    phase's state, and the report when this phase concluded the session."""

    fold_id: str
    phase: str
    state_read: dict[str, Any] = free_form("the inference server's state as read before scoring")
    scores_sha256: str
    prompts: int
    phases: list[FoldPhaseState]
    equivalence: Literal["unproven", "proven", "failed"]
    report: FoldReport | None = None
