"""The answer models of the checkpoint and tree routes (feature 021, P3):
``api/v1/endpoints/checkpoints.py`` and ``api/v1/endpoints/tree.py``.

Documentation only (MF9): the routes still return their dicts, and these models change what the
OpenAPI document (and so the published answer contract) says about them, nothing else. Each class
names the function that builds the shape it describes.
"""

from pydantic import BaseModel, Field

from .answers_common import NextStep, may_be_absent
from .answers_documents import CheckpointManifestDocument
from .answers_jlens import WeightsIdentity
from .answers_runs import RunDefineRunAnswer, RunResumeRecord
from .answers_runtypes import AdapterRow

# ---------------------------------------------------------------------------- manifest pieces


class CheckpointScoreRecord(BaseModel):
    """A ``ScoreRecord`` as a checkpoint manifest recorded it, passed through
    (``checkpoint-manifest-v1.json#/$defs/ScoreRecord``; ``services/reindex.py``,
    ``services/checkpoints/lineage.py:_node``, ``services/tree.py:_test_record``)."""

    set: str
    score: float
    n: int
    floor: float | None = may_be_absent(description="Not required by the manifest schema.")
    provider: str | None = may_be_absent(description="Not required by the manifest schema.")


class CheckpointOptimizerIdentity(BaseModel):
    """A manifest's optimizer identity, passed through
    (``checkpoint-manifest-v1.json#/$defs/OptimizerIdentity``)."""

    name: str
    state: str
    config_hash: str | None = may_be_absent(description="Not required by the manifest schema.")


class CheckpointMergedAdapter(BaseModel):
    """A manifest's merged adapter, passed through
    (``checkpoint-manifest-v1.json#/$defs/MergedAdapter``)."""

    name: str
    step: int
    manifest_sha256: str | None = may_be_absent(description="Not required by the manifest schema.")


class CheckpointImportedFrom(BaseModel):
    """A saved base's source: the manifest's ``imported_from`` (``$defs.ImportedBase``)."""

    source_kind: str = Field(description="local_directory or hub.")
    source: str = Field(description="The directory or Hub repository the weights came from.")
    revision: str | None = Field(
        default=None, description="The Hub revision; null for a directory."
    )
    source_weights_sha256: str = Field(
        description="The source's own weights digest when saved; the checkpoint is a copy."
    )


class CheckpointIndexRow(BaseModel):
    """One indexed checkpoint (``services/reindex.py:_checkpoint_payload``)."""

    name: str
    run_id: str
    step: int
    domain: str | None
    domain_state: str
    domain_display: str
    #: Null on a saved base (024 11.2 option A), which ran no training step; where it came
    #: from is ``imported_from``. Live 2026-12-25: a ``str`` here refused every list holding one.
    signal_source: str | None = Field(
        description="The training signal source; null on a saved base (see imported_from)."
    )
    parent: str | None
    base_model: str
    merged_adapter: CheckpointMergedAdapter | None
    #: Feature 026: the fold that wrote this checkpoint (``mf_folds.id``), or null.
    fold_id: str | None = None
    #: 024 11.2 option A: where a saved base came from (the manifest's ``imported_from``), or
    #: null on every trained, folded or merged checkpoint.
    imported_from: CheckpointImportedFrom | None = Field(
        default=None,
        description="Where a saved base came from and its source digest; null otherwise.",
    )
    #: FR-026.14: the fold's equivalence mark - ``proven``, ``unproven`` (no report yet),
    #: ``failed`` or ``control`` (a folded control, never handed on) - or null when no fold
    #: wrote this checkpoint. Only ``proven`` may be a run's base (``fold_not_proven``). A plain
    #: string in the contract: a new enum on an open answer reads as a breaking constraint.
    fold_equivalence: str | None = Field(
        default=None,
        description=(
            "proven, unproven, failed or control when a fold wrote this checkpoint; null otherwise."
        ),
    )
    weights_sha256: str
    manifest_sha256: str
    selector_hash: str | None
    grader_hash: str | None
    optimizer: CheckpointOptimizerIdentity | None
    test: CheckpointScoreRecord | None
    retention: CheckpointScoreRecord | None
    path: str
    created_at: str
    math_fix_version: str | None = Field(
        description="ENH-018 label: enh018-028 if written after the corrections; null = before."
    )
    computed_before_label: str | None = Field(
        description="'computed before enh018-028' when math_fix_version is null; null otherwise."
    )


# ---------------------------------------------------------------------------- checkpoints


class CheckpointPendingSave(BaseModel):
    """The recorded save request (``services/checkpoints/requests.py:request_save``)."""

    run_id: str
    requested_at: str
    request_count: int


class CheckpointRequestCheckpointAnswer(BaseModel):
    """``POST /api/v1/runs/{run_id}/checkpoints``
    (``api/v1/endpoints/checkpoints.py:request_checkpoint``)."""

    run_id: str
    accepted: bool
    pending_save: CheckpointPendingSave


class CheckpointListAllCheckpointsAnswer(BaseModel):
    """``GET /api/v1/checkpoints`` (``api/v1/endpoints/checkpoints.py:list_all_checkpoints``)."""

    checkpoints: list[CheckpointIndexRow]
    count: int
    total: int


class CheckpointListRunCheckpointsAnswer(BaseModel):
    """``GET /api/v1/runs/{run_id}/checkpoints``
    (``api/v1/endpoints/checkpoints.py:list_run_checkpoints``)."""

    run_id: str
    checkpoints: list[CheckpointIndexRow]
    latest_step: int | None
    steps_on_disk: list[int]
    adapters: list[AdapterRow] = Field(
        default_factory=list,
        description="The run's indexed adapters, newest first: an adapter run saves these, not "
        "checkpoints (2026-12-24).",
    )
    next_steps: list[NextStep] = Field(default_factory=list)


class CheckpointProviderSource(BaseModel):
    """One slot's provider and the source that said so
    (``services/checkpoints/provider_source.py:provider_sources``)."""

    record: CheckpointScoreRecord | None
    provider: str | None
    source: str


class CheckpointProviderSources(BaseModel):
    """The labelled provider join (``services/checkpoints/provider_source.py:provider_sources``)."""

    test: CheckpointProviderSource
    retention: CheckpointProviderSource


class CheckpointGetCheckpointAnswer(BaseModel):
    """``GET /api/v1/runs/{run_id}/checkpoints/{step}``
    (``api/v1/endpoints/checkpoints.py:get_checkpoint``, ``_manifest_response``)."""

    run_id: str
    step: int
    manifest: CheckpointManifestDocument
    manifest_sha256: str
    provider_sources: CheckpointProviderSources
    weights_identity: WeightsIdentity = Field(
        description="What names these exact weights, from the manifest."
    )
    fold_equivalence: str | None = Field(
        default=None,
        description=(
            "proven, unproven, failed or control when a fold wrote this checkpoint "
            "(only proven may be a run's base); null otherwise."
        ),
    )


class CheckpointVerifyCheckpointAnswer(BaseModel):
    """``POST /api/v1/runs/{run_id}/checkpoints/{step}/verify``
    (``api/v1/endpoints/checkpoints.py:verify_checkpoint``)."""

    run_id: str
    step: int
    match: bool
    expected: str
    actual: str


class CheckpointLineageNode(BaseModel):
    """One checkpoint in a chain (``services/checkpoints/lineage.py:LineageNode.as_dict``)."""

    name: str
    run_id: str
    step: int
    domain: str | None
    domain_state: str
    domain_display: str
    parent: str | None
    base_model: str
    test: CheckpointScoreRecord | None
    merged_adapter: CheckpointMergedAdapter | None
    weights_sha256: str | None
    stale_lens_boundary: bool | None = Field(
        description="A lens fitted on the parent is stale here; null: not compared."
    )
    stale_lens_reason: str
    stale_lens_sentence: str


class CheckpointGetLineageAnswer(BaseModel):
    """``GET /api/v1/runs/{run_id}/checkpoints/{step}/lineage``
    (``services/checkpoints/lineage.py:Lineage.as_dict``)."""

    run_id: str
    step: int
    nodes: list[CheckpointLineageNode]
    terminated: str
    terminated_at: str | None


# ---------------------------------------------------------------------------- continue, branch


class ContinueOptimizerDecision(BaseModel):
    """The trainer-state decision (``services/checkpoints/resume.py:ResumePlan.as_dict``)."""

    state: str
    reason: str


class ContinueConfigHashChange(BaseModel):
    """The optimizer hash recorded and configured
    (``services/checkpoints/resume.py:ResumePlan.as_dict``)."""

    recorded: str | None
    configured: str | None


class ContinueResumePlan(BaseModel):
    """A continue's or a branch's plan (``services/checkpoints/resume.py:ResumePlan.as_dict``)."""

    run_id: str
    source_run_id: str
    step: int
    directory: str
    name: str
    base_model: str
    parent: str
    optimizer: ContinueOptimizerDecision
    steps_with_trainer_state: list[int]
    config_hash_changed: ContinueConfigHashChange | None
    is_branch: bool
    weights_sha256: str


class ContinuePlanAnswer(BaseModel):
    """``POST /api/v1/runs/{run_id}/continue`` without ``submit``: the plan, 200
    (``api/v1/endpoints/checkpoints.py:continue_run``)."""

    plan: ContinueResumePlan
    run_status: str
    next_steps: list[NextStep]


class ContinueSubmittedAnswer(BaseModel):
    """``POST /api/v1/runs/{run_id}/continue`` with ``submit: true``: the submission, 202
    (``services/run_continue.py:submit_continue``,
    ``api/v1/endpoints/checkpoints.py:continue_run``).
    """

    plan: ContinueResumePlan
    submitted: bool
    resume: RunResumeRecord
    run: RunDefineRunAnswer
    run_status: str


class CheckpointBranchRunAnswer(BaseModel):
    """``POST /api/v1/runs/{run_id}/checkpoints/{step}/branch``
    (``api/v1/endpoints/checkpoints.py:branch_run``)."""

    plan: ContinueResumePlan
    next_steps: list[NextStep]


# ---------------------------------------------------------------------------- tree


class TreeResolvedEdge(BaseModel):
    """One edge's target and resolution (``schemas/tree.py:ResolvedEdge``, dumped as JSON)."""

    target: str | None
    state: str


class TreeForestEdge(BaseModel):
    """One edge of the forest (``schemas/tree.py:TreeEdge``, dumped as JSON)."""

    child: str
    parent: str
    edge: str
    state: str


class TreeForestNode(BaseModel):
    """One artifact in the forest (``schemas/tree.py:TreeNode``, dumped as JSON by
    ``services/reindex.py:checkpoint_tree``)."""

    name: str
    kind: str
    run_id: str
    step: int
    domain: str | None
    domain_state: str
    domain_display: str
    parent: TreeResolvedEdge | None
    base: TreeResolvedEdge | None
    base_manifest_sha256: str | None
    merged: TreeResolvedEdge | None
    merged_step: int | None
    merged_verification: str | None
    test: CheckpointScoreRecord | None
    manifest_sha256: str | None
    path: str
    run_indexed: bool
    index_stale: bool
    weights_sha256: str | None
    stale_lens_boundary: bool | None = Field(
        description="A lens fitted on the parent is stale here; null: not compared."
    )
    stale_lens_reason: str
    stale_lens_sentence: str
    fold_id: str | None = Field(default=None, description="026: the fold that wrote this node.")
    imported_from: CheckpointImportedFrom | None = Field(
        default=None, description="Where a saved base came from; null on every other node."
    )
    fold_equivalence: str | None = Field(
        default=None,
        description=(
            "proven, unproven, failed or control when a fold wrote this node; null "
            "otherwise. The tree screen marks every value but proven."
        ),
    )


class TreeForestPage(BaseModel):
    """The node page (``schemas/tree.py:TreePage``, dumped as JSON)."""

    limit: int
    offset: int
    total: int


class TreeGetTreeAnswer(BaseModel):
    """``GET /api/v1/tree`` (``services/tree.py:compose``
    via ``services/reindex.py:checkpoint_tree``)."""

    nodes: list[TreeForestNode]
    edges: list[TreeForestEdge]
    page: TreeForestPage
    index_stale: list[str]


class CheckpointSaveBaseJobAnswer(BaseModel):
    """``GET /checkpoints/save-base/{job_id}``: one save of a base model and its outcome."""

    job_id: str = Field(description="The save's id (sbj_...).")
    status: str = Field(description="queued, running, succeeded or failed.")
    source_kind: str = Field(description="local_directory or hub.")
    source: str = Field(description="The directory or Hub repository being saved.")
    revision_requested: str | None = Field(description="The revision the request named.")
    revision_resolved: str | None = Field(description="The Hub commit it resolved to.")
    task_id: str | None = Field(description="The Celery task id, to correlate worker logs.")
    checkpoint: str | None = Field(description="The checkpoint written, once succeeded.")
    run_id: str | None = Field(description="import-NAME-DIGEST, once succeeded.")
    already_saved: bool | None = Field(description="True: these bytes were saved before.")
    error_code: str | None = Field(description="The refusal code, once failed.")
    error_message: str | None = Field(description="What went wrong and what to do, once failed.")
    created_at: str | None = Field(description="When the save was requested (UTC).")
    updated_at: str | None = Field(description="The last status change (UTC).")


class CheckpointSaveBaseJobListAnswer(BaseModel):
    """``GET /checkpoints/save-base``: recent saves, newest first."""

    jobs: list[CheckpointSaveBaseJobAnswer] = Field(description="Newest first.")


class CheckpointSaveBaseAnswer(BaseModel):
    """``POST /checkpoints/save-base``: the save is queued (or was already), in host memory."""

    job_id: str | None = Field(
        description="Follow it with GET /checkpoints/save-base/{job_id}; null when already saved."
    )
    save_status: str = Field(description="queued, running, succeeded or failed.")
    queued: bool = Field(description="True: a save of this source is queued or running.")
    deduplicated: bool = Field(
        description="True: one was already in flight for this source; it is returned, none added."
    )
    already_saved: bool = Field(
        description="True: this Hub commit is already a checkpoint; nothing was queued."
    )
    task_id: str | None = Field(default=None, description="The Celery task id.")
    checkpoint: str | None = Field(default=None, description="The checkpoint, when known.")
    run_id: str | None = Field(default=None, description="import-NAME-DIGEST, when known.")
    source: str = Field(description="The directory or Hub repository being saved.")
    source_kind: str = Field(description="local_directory or hub.")
    revision_requested: str | None = Field(default=None, description="The revision named.")
    revision_resolved: str | None = Field(default=None, description="The Hub commit.")
    error_code: str | None = Field(default=None, description="The refusal code, if it failed.")
    error_message: str | None = Field(default=None, description="Why it failed, if it did.")
    created_at: str | None = Field(default=None, description="When the save was requested.")
    updated_at: str | None = Field(default=None, description="The last status change.")
    param_count: int | None = Field(description="Parameters read from the weight headers.")
    next_steps: list[NextStep] = Field(default_factory=list)


class ReindexIndexed(BaseModel):
    """How many rows each index table was rebuilt with (``services/reindex.py:report_payload``)."""

    checkpoints: int
    adapters: int
    folds: int
    parts: int
    split_rows: int
    steps: int
    batches: int
    scores: int
    watchlist_scores: int
    definitions: int
    packs: int


class ReindexRefused(BaseModel):
    """One artifact, run or table the reindex could not index, and why."""

    item: str = Field(description="A manifest path, a run id or a table name.")
    code: str
    message: str


class ReindexAnomaly(BaseModel):
    """An artifact indexed despite a nonconforming manifest."""

    name: str
    anomaly: str


class ReindexAnswer(BaseModel):
    """``POST /reindex``: the index rebuilt from disk (``services/reindex.py:run_reindex``)."""

    root: str = Field(description="The checkpoint root the manifests were read from.")
    indexed: ReindexIndexed
    refused: list[ReindexRefused]
    anomalies: list[ReindexAnomaly]
