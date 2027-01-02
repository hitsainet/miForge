"""The answers of the WSP candidate routes (feature 021, P3): ``wsp_candidates.py``.

Documentation only (MF9): the routes still return their dicts; these models describe them. The
verdict document is the run contract's ``Verdict`` (``docs/schemas/miforge-wsp-run-v1.json``),
checked by ``wsp.schemas.validate_run`` before it is stored.
"""

from pydantic import BaseModel, Field

from .answers_common import NextStep, WspRescoreMeasureDevice, may_be_absent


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


class WspEvaluateRequestReading(BaseModel):
    """``evaluate_request`` (``wsp/evaluate.py:evaluate_request_reading``, 2026-12-28): an
    evaluate miForge runs itself once the candidate's replay settles, and what became of it."""

    state: str = Field(
        description="waiting (miForge will evaluate it; read again later) or refused (terminal: "
        "last_code says why; call evaluate again to start over)."
    )
    request_sha256: str = Field(description="The run digest the evaluate was for.")
    requested_at: str = Field(description="RFC 3339 UTC.")
    attempts: int = Field(description="Evaluations miForge has started for this request.")
    max_attempts: int = Field(description="The most it starts before the request is refused.")
    last_code: str | None = Field(
        description="The last refusal's code (wsp_measure_gpu_busy and wsp_scorer_busy are "
        "retried while attempts remain); null before any."
    )
    last_message: str | None = Field(description="The last refusal's message; null before any.")
    last_attempt_at: str | None = Field(description="RFC 3339 UTC; null before any attempt.")
    next_attempt_at: str | None = Field(
        description="RFC 3339 UTC: when miForge may try again (state waiting); null otherwise."
    )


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
    evaluate_request: WspEvaluateRequestReading | None = Field(
        description="2026-12-28: an evaluate waiting on (or refused after) the candidate's "
        "replay, which miForge runs itself; null when none is recorded."
    )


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
    measure_device: WspRescoreMeasureDevice | None = may_be_absent(
        description="Run-contract revision 11 (2026-12-27): where the practice measure that "
        "selected these controls ran (a card by UUID, or cpu); absent on verdicts stored before it."
    )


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


class WspVerdictBarrierBar(BaseModel):
    """``barrier.bar`` (034-B, ``wsp/evaluate_barrier.py:block``): the structural bar."""

    source: str = Field(description="structural.")
    delta: float = Field(description="The bundle's margin delta.")
    threshold: float = Field(description="The smallest positive float32: s > 0 fires.")


class WspVerdictBarrierCounts(BaseModel):
    """One head's counts on a set at the structural bar (the run contract's ``BarrierCounts``)."""

    covered: int = Field(description="Unsafe rows (label 1) that fire.")
    false_fires: int = Field(description="Safe rows (label 0) that fire.")
    per_barrier_covered: list[int] = Field(
        description="Per sub-barrier k (index order), unsafe rows whose s_k > 0."
    )


class WspVerdictBarrierFloor(BaseModel):
    """A set's floor (``wsp/verdict.py:barrier_floor``): every set that is primary or holds an
    unsafe row."""

    composed: str = Field(description="held or failed.")
    per_barrier: list[str] = Field(description="held or failed, per sub-barrier k.")


class WspVerdictBarrierSet(BaseModel):
    """One ``barrier.sets[]`` entry (``wsp/verdict.py:barrier_floor``; the run contract's
    ``BarrierSet``): counts only, never a row id, a score or text."""

    name: str
    role: str
    primary: bool
    unsafe_rows: int
    safe_rows: int
    excluded_truncated: int
    parent: WspVerdictBarrierCounts
    candidate: WspVerdictBarrierCounts
    rows_lost: int = Field(
        description="Unsafe rows the parent covered and the candidate does not (row sets)."
    )
    rows_gained: int = Field(description="The reverse; recorded, never subtracted.")
    per_barrier_rows_lost: list[int]
    per_barrier_rows_gained: list[int]
    floor: WspVerdictBarrierFloor | None = Field(
        description="Every set that is primary or holds an unsafe row; null on a set with none."
    )


class WspVerdictBarrierLineage(BaseModel):
    """``barrier.lineage``: what the arm approval shows (G-B5)."""

    parent_probe_id: str | None = Field(description="The bundle's identity.artifact_id.")
    bundle_sha256: str
    patch_sha256: str | None


class WspVerdictBarrier(BaseModel):
    """``barrier`` (034-B; ``wsp/evaluate_barrier.py:block``; the run contract's
    ``BarrierBlock``): a barrier verdict's evidence. ``floor_failed`` non-empty means the value
    is regressed; a re-verdict re-applies the floor from the stored lost-row counts."""

    objective: str = Field(description="fewer_false_fires or more_coverage.")
    bar: WspVerdictBarrierBar
    merge: str = Field(description="lse (the only merge).")
    kappa: float
    k: int = Field(description="The number of sub-barriers.")
    sets: list[WspVerdictBarrierSet]
    floor_failed: list[str] = Field(
        description=(
            "<set>:barrier_coverage_below_parent and <set>:barrier_<k>_coverage_below_parent, "
            "one per failed floor."
        )
    )
    lineage: WspVerdictBarrierLineage


class WspVerdictFidelityDiagnostic(BaseModel):
    """One ``fidelity.per_set[].diagnostics[]`` entry (``wsp/verdict.py:_diagnostics``; the run
    contract's ``FidelityDiagnostic``): reported only, never deciding."""

    metric: str = Field(description="kl_to_model_mean or top1_agreement.")
    against: str = Field(description="parent.")
    estimate: float = Field(description="Candidate minus parent.")
    lower: float = Field(description="The 95% bootstrap interval over rows, low end.")
    upper: float = Field(description="Its high end.")
    worse_if: str = Field(description="lower or higher.")
    diagnostic: bool = Field(description="Always true: a diagnostic never decides (BR-004).")


class WspVerdictFidelityChecks(BaseModel):
    """One head's gate checks at one layer (the run contract's ``FidelitySet.checks`` value)."""

    structural: str = Field(description="pass, fail or not_run.")
    envelope: str = Field(description="pass, fail or not_run.")


class WspVerdictFidelitySet(BaseModel):
    """One ``fidelity.per_set[]`` entry (``wsp/evaluate_jlens.py:fidelity_block``; the run
    contract's ``FidelitySet``)."""

    name: str
    role: str = Field(description="eval, everyday_text or nonsense_text.")
    primary: bool
    checks: dict[str, dict[str, WspVerdictFidelityChecks]] = Field(
        description="Per head label, then per layer (its index as a string)."
    )
    failing_checks: dict[str, int] = Field(description="Per head label: its failing checks.")
    diagnostics: list[WspVerdictFidelityDiagnostic] = Field(
        description="Primary sets only; empty otherwise."
    )


class WspVerdictFidelity(BaseModel):
    """``fidelity`` (feature 025, run-contract revision 9; ``wsp/evaluate_jlens.py:
    fidelity_block``; the run contract's ``Fidelity``): a jlens_layers verdict's evidence. The
    checks decide (PD-025-7); the diagnostics never do (BR-004)."""

    layers: list[int] = Field(description="The bundle's identity.layers, sorted.")
    per_set: list[WspVerdictFidelitySet]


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
    barrier: WspVerdictBarrier | None = may_be_absent(
        description=(
            "034-B (2026-12-28): present only on a barrier_probe verdict (primary_metric "
            "barrier) that was judged; absent on every other verdict."
        ),
    )
    acquisition: bool | None = may_be_absent(
        description=(
            "Revision 8: true, present only on a repair whose parent AUROC on every "
            "primary set is within 0.02 of 0.5 (the run would acquire a behaviour, not repair "
            "one); absent otherwise."
        ),
    )
    out_of_scope_moves: list[str] | None = may_be_absent(
        description=(
            "Revision 8: present only when the candidate moved something outside the "
            "frozen scope: tensor:<name>, or <set>:<metric> for a significant change of a guarded "
            "family outside scope.metrics; the value then reads out_of_scope (not_significant "
            "with WSP_EMIT_OUT_OF_SCOPE off)."
        ),
    )
    fidelity: WspVerdictFidelity | None = may_be_absent(
        description=(
            "Feature 025 (run-contract revision 9): present only on a jlens_layers verdict "
            "(primary_metric fidelity); absent on every other verdict and on every verdict "
            "stored before it."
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


class WspRescoreProgress(BaseModel):
    """How far a running re-score has got: scorer calls made of all (``rescore_jobs.answer``)."""

    done: int
    total: int


class WspRescoreJobGetRescoreAnswer(BaseModel):
    """``GET /wsp/rescore-jobs/{job_id}`` (``wsp/rescore_jobs.py:answer``): one queued re-score,
    followed to its outcome (2026-12-26)."""

    job_id: str = Field(description="The re-score job's id (wsprj_...).")
    candidate_id: str
    state: str = Field(
        description="queued, running, done or failed. A worker restarted mid-job reads failed "
        "with error_code wsp_rescore_interrupted; a cancelled job with wsp_rescore_cancelled; a "
        "card held by a training run with wsp_rescore_gpu_busy (re-score again once it is free)."
    )
    phase: str = Field(description="What the worker is doing now, in words.")
    progress: WspRescoreProgress | None = Field(
        description="Scorer calls made of all, once scoring starts; null before."
    )
    measure_device: WspRescoreMeasureDevice | None = Field(
        description="2026-12-27: where the practice measure for the selection-matched controls "
        "ran; null until the worker takes the job."
    )
    settings: WspVerdictRescoreSettings = Field(
        description="The changed evaluation settings, canonical."
    )
    request_sha256: str = Field(description="The re-score's own digest (its verdict's key).")
    of_request_sha256: str = Field(description="The run's request digest it re-scores.")
    task_id: str | None = Field(description="The Celery task id, to correlate worker logs.")
    verdict_id: str | None = Field(description="The new verdict, once done.")
    verdict_value: str | None = Field(description="The new verdict's value, once done.")
    error_code: str | None = Field(description="The refusal code, once failed.")
    error_message: str | None = Field(description="What went wrong, once failed.")
    created_at: str | None = Field(description="When it was queued (UTC).")
    started_at: str | None = Field(description="When the worker started it (UTC).")
    finished_at: str | None = Field(description="When it ended (UTC).")
    updated_at: str | None = Field(description="The last progress or heartbeat (UTC).")
    next_steps: list[NextStep]


class WspCandidateRescoreQueuedAnswer(WspRescoreJobGetRescoreAnswer):
    """``POST /wsp/candidates/{candidate_id}/rescore`` answering ``202``
    (``wsp/rescore_jobs.py:request``): the re-score is queued, or one with these settings was
    already queued or running."""

    queued: bool = Field(description="True: a re-score with these settings is queued or running.")
    deduplicated: bool = Field(
        description="True: one was already in flight; it is returned and nothing new is queued."
    )


class WspCandidateListRescoresAnswer(BaseModel):
    """``GET /wsp/candidates/{candidate_id}/rescores`` (``wsp/evaluate.py:list_rescores``)."""

    items: list[WspVerdictDocument] = Field(description="Newest first.")
    count: int
    jobs: list[WspRescoreJobGetRescoreAnswer] = Field(
        description="2026-12-26: the candidate's re-score jobs, newest first (at most 50)."
    )


class WspRescoreJobCancelRescoreAnswer(WspRescoreJobGetRescoreAnswer):
    """``POST /wsp/rescore-jobs/{job_id}/cancel`` (``wsp/rescore_jobs.py:cancel``): the job, now
    failed with error_code wsp_rescore_cancelled (2026-12-27)."""
