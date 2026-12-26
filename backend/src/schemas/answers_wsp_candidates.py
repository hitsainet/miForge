"""The answers of the WSP candidate routes (feature 021, P3): ``wsp_candidates.py``.

Documentation only (MF9): the routes still return their dicts; these models describe them. The
verdict document is the run contract's ``Verdict`` (``docs/schemas/miforge-wsp-run-v1.json``),
checked by ``wsp.schemas.validate_run`` before it is stored.
"""

from pydantic import BaseModel, Field

from .answers_common import may_be_absent


class WspCandidateParent(BaseModel):
    """A candidate's ``parent`` (``wsp_candidates.py:_summary``, ``get_lineage``)."""

    kind: str = Field(description="bundle, bundle_zeroed, candidate or checkpoint.")
    ref: str = Field(description="bundle_sha256, candidate_id or checkpoint name.")


class WspCandidateTensorAppend(BaseModel):
    """A patch tensor's ``append`` (``miforge-wsp-patch-v1.json`` ``Append``)."""

    axis: int
    count: int


class WspCandidateTensor(BaseModel):
    """One ``tensors[]`` entry: the patch manifest's tensor, stored whole at intake
    (``wsp/runs.py:record_candidate``; ``miforge-wsp-patch-v1.json`` ``PatchTensor``)."""

    index: int
    name: str
    dtype: str
    form: str = Field(description="sparse, lowrank or dense.")
    shape: list[int] = Field(description="The base shape.")
    edited_shape: list[int] = Field(description="Equal to shape unless append.")
    base_sha256: str
    edited_sha256: str
    changed_entries: int
    l2_delta: float
    max_abs_delta: float
    rank: int | None = Field(description="lowrank only.")
    append: WspCandidateTensorAppend | None = Field(description="SAE features only.")


class WspVerdictReading(BaseModel):
    """A verdict as the candidate routes show it (``wsp_candidates.py:_verdict``,
    ``wsp/standing.py:reading``)."""

    verdict_id: str
    value: str = Field(description="The stored verdict value.")
    math_fix_version: str | None = Field(
        description="ENH-018 label: enh018-028 if written after the corrections; null = before."
    )
    computed_before_label: str | None = Field(
        description="'computed before enh018-028' when math_fix_version is null; null otherwise."
    )
    standing: str = Field(
        description=(
            "improved only when confirmed; improved_unconfirmed; mixed:<first guard> for a mixed "
            "value (A2, D33); else the value."
        )
    )
    not_blind: list[str] = Field(
        description=(
            "A2 (D32), a flag and never a block: heldout_reused:<set> and/or "
            "selected_with_heldout; empty when blind or decided before A2."
        )
    )
    confirmed_by: list[str] = Field(description="The primary sets that confirm an improved value.")


class WspCandidateSummary(BaseModel):
    """One candidate (``wsp_candidates.py:_summary``), as list and get show it."""

    candidate_id: str
    run_id: str
    parent: WspCandidateParent
    bundle_base_sha256: str
    patch_sha256: str
    changed_entries: int
    tensors: list[WspCandidateTensor]
    created_at: str = Field(description="RFC 3339 UTC.")
    verdict: WspVerdictReading | None = Field(description="Null until the candidate is evaluated.")


class WspCandidateListCandidatesAnswer(BaseModel):
    """``GET /wsp/candidates`` (``wsp_candidates.py:list_candidates``)."""

    candidates: list[WspCandidateSummary] = Field(description="Newest first.")


class WspCandidateGetCandidateAnswer(WspCandidateSummary):
    """``GET /wsp/candidates/{candidate_id}`` (``wsp_candidates.py:get_candidate``)."""


class WspCandidateLineageStep(BaseModel):
    """One ``steps[]`` entry (``wsp_candidates.py:get_lineage``), bundle first."""

    candidate_id: str
    run_id: str
    parent: WspCandidateParent
    patch_sha256: str
    provider: str | None = Field(description="Null when the step's run row is gone.")
    provider_version: str | None = Field(description="Null when the step's run row is gone.")
    transcript_sha256: str | None
    verdict: WspVerdictReading | None


class WspCandidateGetLineageAnswer(BaseModel):
    """``GET /wsp/candidates/{candidate_id}/lineage`` (``wsp_candidates.py:get_lineage``)."""

    candidate_id: str
    bundle_sha256: str | None = Field(description="The first step's run's bundle.")
    steps: list[WspCandidateLineageStep]


# ----------------------------------------------------------------------------- the verdict


class WspVerdictTensorSize(BaseModel):
    """One ``tensors[]`` entry of the edit size (A2, FR-016.58; ``wsp/edit_size.py:size``)."""

    name: str
    class_: str = Field(alias="class", description="output or internal.")
    changed_entries: int
    rows: list[int] = Field(description="Changed row indices of a 2-D tensor (at most 64).")
    rows_changed: int


class WspVerdictDeltaFigures(BaseModel):
    """``control_figures.candidate`` / ``.control_post_cast`` (``wsp/evaluate.py:_figures``)."""

    changed_entries: int
    l2_delta: float
    relative_l2: float | None = may_be_absent(
        description=(
            "A2: ||delta|| / ||theta_0|| over the touched tensors, theta_0 the "
            "parent's values; absent before A2."
        )
    )
    tensors: list[WspVerdictTensorSize] | None = may_be_absent(
        description="A2: the tensors touched, each with its class and changed rows."
    )
    class_: str | None = may_be_absent(alias="class", description="A2: output, internal or both.")
    token_rows: list[int] | None = may_be_absent(
        description="A2: token ids of changed embedding rows; [] for a probe."
    )


class WspVerdictControlFigures(BaseModel):
    """``control_figures`` (``wsp/evaluate.py:material``)."""

    candidate: WspVerdictDeltaFigures
    control_post_cast: WspVerdictDeltaFigures


class WspVerdictScorer(BaseModel):
    """``scorer`` (``wsp/evaluate.py:_base_document``)."""

    owner: str
    contract: str = Field(description="miworkbench-wsp-scoring-v1.")
    call_id: str = Field(description="Empty when the scorer was never called.")
    metrics_agree: bool
    call_ids: list[str] | None = may_be_absent(
        description="A2: every call's id when the request was split at the per-call head cap."
    )


class WspVerdictControl(BaseModel):
    """One ``controls[]`` entry (A2, D29/D30; ``wsp/evaluate.py:_control_record``)."""

    label: str | None = Field(
        description="control, control:<n>; null for a not_selected direction (no head)."
    )
    n: int
    seed: int = Field(description="int(content_sha256[:8], 16) + n.")
    variant: str = Field(description="permuted, targeted, untargeted or same_support.")
    selection: str = Field(description="selected or not_selected.")
    step: float | None = Field(description="The ladder step submitted; null when none applies.")
    evaluations: int = Field(description="Practice evaluations charged to the editor's N_eval.")
    practice_auroc: float | None
    rms_logit_change: float | None
    pre_cast: WspVerdictDeltaFigures | None
    post_cast: WspVerdictDeltaFigures | None


class WspVerdictControlSelection(BaseModel):
    """``control_selection`` (A2, D29; ``wsp/evaluate.py:material``)."""

    k: int = Field(description="Directions per variant (WSP_CONTROL_DIRECTIONS).")
    ladder: list[float]
    n_eval: int = Field(description="The editor's evaluation budget each direction had.")
    candidate_rms_logit_change: float
    parent_practice_auroc: float | None
    selected: int
    not_selected: int


class WspVerdictCompleteness(BaseModel):
    """``completeness`` (``wsp/verdict.py:decide``)."""

    ok: bool
    missing: list[str] = Field(
        description="heldout_set_missing:<n>, heldout_set_too_small:<n>, baseline_missing:<k>."
    )


class WspVerdictBar(BaseModel):
    """A head's ``bar`` (``wsp/evaluate.py:_set_verdict``), from the scorer's answer."""

    threshold: float | None
    source: str
    target_fpr: float
    realised_fpr: float


class WspVerdictHead(BaseModel):
    """One ``per_set[].heads[]`` entry (``wsp/evaluate.py:_set_verdict``)."""

    label: str = Field(description="parent, candidate, control, control:<n> or baseline:<kind>.")
    auroc: float | None
    recall_at_bar: float | None
    false_alarms_at_bar: int | None
    false_alarm_rate: float | None = Field(description="false_alarms_at_bar / negatives.")
    bar: WspVerdictBar | None = Field(
        description="Always an object from this code; the run contract allows null."
    )
    fvu: float | None = Field(description="SAE only; null for a probe.")
    l0: float | None = Field(description="SAE only; null for a probe.")
    dead_fraction: float | None = Field(description="SAE only; null for a probe.")
    scores_sha256: str
    identical_to_parent: bool | None = may_be_absent(
        description=(
            "A baseline:<kind> head only (absent on every other head, and on a verdict stored "
            "before 2026-11-28): true when its scores_sha256 equals the parent head's on the same "
            "set, so the baseline ranks every row exactly as the parent does. It stays among the "
            "baselines improved must beat: beating it is beating the parent, which is already "
            "required."
        ),
    )


class WspVerdictDelta(BaseModel):
    """One ``per_set[].deltas[]`` entry (``wsp/verdict.py:decide``)."""

    metric: str
    against: str = Field(description="A head label.")
    estimate: float
    lower: float
    upper: float
    worse_if: str = Field(description="lower or higher.")


class WspVerdictGroup(BaseModel):
    """One ``per_set[].groups.items[]`` entry (``wsp/evaluate.py:group_figures``; D31)."""

    id: str = Field(description="The scorer's opaque group id, never the group's value.")
    rows: int
    positives: int
    negatives: int
    auroc: dict[str, float | None] = Field(
        description="Keyed by head label; null when the group lacks a class."
    )


class WspVerdictGroups(BaseModel):
    """A set's ``groups`` (``wsp/evaluate.py:group_figures``; D31): its results by prompt group."""

    key: str = Field(description="source, template, camera, location or sequence.")
    count: int
    items: list[WspVerdictGroup] = Field(description="At most 256, by id.")
    truncated: bool


class WspVerdictSet(BaseModel):
    """One ``per_set[]`` entry (``wsp/evaluate.py:_set_verdict``)."""

    name: str
    role: str
    primary: bool
    rows: int
    positives: int
    negatives: int
    excluded_truncated: int
    truncated_fired: dict[str, int] = Field(
        description="Keyed by head label: the set's truncated rows that fire at that head's bar."
    )
    heldout_uses: int = Field(description="The set's count after this evaluation.")
    heads: list[WspVerdictHead]
    deltas: list[WspVerdictDelta]
    value: str
    resample_unit: str | None = may_be_absent(
        description="A2 (D31): row or group:<key>; absent on a verdict decided before A2."
    )
    eta_twin: float | None = may_be_absent(
        description=(
            "A2: a primary set's eta_twin (0 = a constant offset); reported, not "
            "gating unless WSP_TWIN_GATES is on."
        )
    )
    groups: WspVerdictGroups | None = may_be_absent(
        description=(
            "D31 (2026-12-26): the set's results by its declared prompt group; present only "
            "when the scorer declared one."
        )
    )


class WspVerdictConstructionSet(BaseModel):
    """One ``construction.per_set[]`` entry (``wsp/evaluate.py:construction``)."""

    name: str
    best_refit: str | None = Field(description="The refit with the highest held-out AUROC here.")
    candidate_auroc: float | None
    refit_auroc: float | None
    gap: float | None = Field(description="candidate_auroc - refit_auroc.")
    lower: float | None = Field(description="The gap's 95% paired-bootstrap interval, low end.")
    upper: float | None
    within_margin: bool


class WspVerdictConstruction(BaseModel):
    """E7's second verdict (``wsp/evaluate.py:construction``; run contract revision 5)."""

    value: str = Field(description="constructed, not_constructed or unmeasured.")
    margin: float | None = Field(description="The frozen request's construct_margin (AUROC).")
    against: str = Field(description="best_refit.")
    reasons: list[str]
    per_set: list[WspVerdictConstructionSet]


class WspVerdictRetentionComponent(BaseModel):
    """One ``retention.components[]`` entry (A2, FR-016.52; ``verdict.retention_components``)."""

    component: str = Field(description="<set> or <set>/<slice>.")
    set: str
    slice: str | None
    positives: int
    parent_recall: float
    candidate_recall: float
    loss_pp: float


class WspVerdictRetention(BaseModel):
    """``retention`` (A2, FR-016.52)."""

    l_ret_pp: float = Field(description="max(0, the largest per-component recall loss), pp.")
    component: str | None
    tau_ret_pp: float
    components: list[WspVerdictRetentionComponent]


class WspVerdictGridCell(BaseModel):
    """One ``sensitivity_grid[]`` cell (A2, FR-016.53)."""

    min_gain_pp: float
    tau_ret_pp: float
    value: str


class WspVerdictTwin(BaseModel):
    """``twin`` (A2, FR-016.54, D35)."""

    gating: bool = Field(description="WSP_TWIN_GATES; false: reported, not gating.")
    eta: dict[str, float | None]


class WspVerdictGuard(BaseModel):
    """One evaluated guard (A2, FR-016.55)."""

    metric: str
    set: str
    tolerance: float
    from_: str = Field(alias="from", description="default, request or a candidate id.")
    status: str = Field(description="held, failed or unmeasured.")


class WspVerdictGuards(BaseModel):
    """``guards`` (A2, FR-016.55)."""

    origin: str = Field(description="frozen or pre_registration.")
    evaluated: list[WspVerdictGuard]
    unregistered: list[str]


class WspVerdictRescoreGuard(BaseModel):
    """One guard a re-score registered (the run contract's ``Guard``)."""

    metric: str
    set: str
    tolerance: float
    from_: str = Field(alias="from", description="request (a re-score's own guards).")


class WspVerdictRescoreSettings(BaseModel):
    """A re-score's changed evaluation settings (``wsp/evaluate.py:rescore_settings``)."""

    primary_sets: list[str] | None = may_be_absent()
    min_gain_pp: float | None = may_be_absent()
    guards: list[WspVerdictRescoreGuard] | None = may_be_absent()
    B: int | None = may_be_absent()


class WspVerdictRescore(BaseModel):
    """A re-score's provenance (``wsp/evaluate.py:rescore``)."""

    of_request_sha256: str = Field(description="The run's own request digest.")
    settings: WspVerdictRescoreSettings


class WspVerdictDocument(BaseModel):
    """The stored verdict document (``wsp/evaluate.py:_base_document``, ``judge``, ``store``);
    the run contract's ``Verdict``."""

    verdict_id: str
    value: str = Field(
        description="improved, not_significant, regressed, no_change, unmeasured or mixed (A2)."
    )
    reasons: list[str]
    request_sha256: str
    statistic: str = Field(description="paired_bootstrap.")
    B: int = Field(description="Bootstrap resamples.")
    seed: int
    ci: float
    control_seed: int
    control_figures: WspVerdictControlFigures
    primary_metric: str
    scorer: WspVerdictScorer
    guarded_comparisons: int = Field(
        description=(
            "Every comparison against the parent that can produce regressed, AUROC included "
            "(ENH-018 028). Recorded, not corrected."
        )
    )
    rules_version: str | None = may_be_absent(
        description=(
            "enh018-028 on verdicts decided under the corrected count; absent reads "
            "'computed before ENH-018 fix 028'."
        )
    )
    completeness: WspVerdictCompleteness
    controls: list[WspVerdictControl] | None = may_be_absent(
        description="A2 (D29/D30): every control, the permuted one first."
    )
    control_selection: WspVerdictControlSelection | None = may_be_absent(description="A2 (D29).")
    same_support: str | None = may_be_absent(description="A2 (D30): applied or not_applicable.")
    not_blind: list[str] | None = may_be_absent(
        description="A2 (D32), a flag: heldout_reused:<set>, selected_with_heldout."
    )
    mixed_guards: list[str] | None = may_be_absent(
        description="A2 (D33): the guards behind mixed, first failing first."
    )
    retention: WspVerdictRetention | None = may_be_absent(description="A2.")
    min_gain_pp: float | None = may_be_absent(description="A2.")
    sensitivity_grid: list[WspVerdictGridCell] | None = may_be_absent(
        description="A2: 16 cells, reported only."
    )
    twin: WspVerdictTwin | None = may_be_absent(description="A2.")
    guards: WspVerdictGuards | None = may_be_absent(description="A2.")
    per_set: list[WspVerdictSet] = Field(description="Empty when the scorer gave no answer.")
    evaluated_at: str = Field(description="RFC 3339 UTC.")
    rescore: WspVerdictRescore | None = may_be_absent(
        description=(
            "2026-12-26: present only on a re-score (POST /wsp/candidates/{id}/rescore): the "
            "settings it changed; request_sha256 is then the re-score's own digest."
        )
    )
    construction: WspVerdictConstruction | None = may_be_absent(
        description=(
            "E7 (2026-12-12): present only for a candidate built from zero (a create session "
            "without keep_weights, or a program create frozen with start zeroed, and its rerun). "
            "constructed when, on every primary set, its held-out AUROC is "
            "within construct_margin of the best practice-only refit's; value keeps its meaning."
        ),
    )


class WspCandidateEvaluateCandidateAnswer(WspVerdictDocument):
    """``POST /wsp/candidates/{candidate_id}/evaluate`` (``wsp/evaluate.py:evaluate``)."""


class WspCandidateGetVerdictAnswer(WspVerdictDocument):
    """``GET /wsp/candidates/{candidate_id}/verdict`` (``wsp_candidates.py:get_verdict``)."""


# ----------------------------------------------------------------------------- held-out uses


class WspHeldoutUse(BaseModel):
    """One ``heldout_uses[]`` row (``wsp_candidates.py:list_heldout_uses``)."""

    owner: str
    set_name: str
    row_ids_sha256: str
    experiment: str = Field(
        description="A2 (D32): the run's caller_ref, or empty; the count is per (set, experiment)."
    )
    heldout_uses: int
    last_used_at: str = Field(description="RFC 3339 UTC.")
    last_candidate_id: str | None


class WspHeldoutListHeldoutUsesAnswer(BaseModel):
    """``GET /wsp/heldout-uses`` (``wsp_candidates.py:list_heldout_uses``)."""

    heldout_uses: list[WspHeldoutUse]


class WspCandidateRescoreCandidateAnswer(WspVerdictDocument):
    """``POST /wsp/candidates/{candidate_id}/rescore`` (``wsp/evaluate.py:rescore``)."""


class WspCandidateListRescoresAnswer(BaseModel):
    """``GET /wsp/candidates/{candidate_id}/rescores`` (``wsp/evaluate.py:list_rescores``)."""

    items: list[WspVerdictDocument] = Field(description="Newest first.")
    count: int
