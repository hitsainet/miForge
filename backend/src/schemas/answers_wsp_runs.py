"""The answers of the WSP run, pool and program routes (feature 021; ``wsp_runs.py``).

Documentation only: the routes still return plain dicts; these models describe them (MF9).
One run row (``list_runs``) is ``WspRunRow``, the authority for its keys: FR-021.13's real-answer
tests (``tests/integration/answers/test_wsp_runs_answer.py``) hold the route's rows to it strictly,
and a consumer's live row-keys test reads it from the committed contract. ``GET /wsp/runs/{id}``
serves the published ``miforge.wsp-run/v1`` document, declared as
``answers_documents.WspRunDocument`` (a ``$ref`` to its ``$id``, FR-021.9).
"""

from pydantic import BaseModel, Field

from schemas.answers_common import JsonValue, WspRescoreMeasureDevice, free_form, may_be_absent
from schemas.wsp_validate import WspStartWarning


class WspRunStartRunAnswer(BaseModel):
    """``POST /wsp/runs`` (``api/v1/endpoints/wsp_runs.py:start_run``): the queued run."""

    run_id: str
    request_sha256: str
    status: str
    warnings: list[WspStartWarning] = Field(
        description="What to know about the queued run; empty when nothing."
    )


class WspRunReplayRunAnswer(BaseModel):
    """``POST /wsp/runs/{id}/replay`` (``api/v1/endpoints/wsp_runs.py:replay_run``)."""

    run_id: str
    request_sha256: str
    status: str


class WspProgramRerunProgramAnswer(BaseModel):
    """``POST /wsp/programs/{sha}/rerun`` (``api/v1/endpoints/wsp_runs.py:rerun_program``)."""

    run_id: str
    request_sha256: str
    status: str


class WspSubmissionAuthor(BaseModel):
    """Who wrote a submitted program: a person (the operator) or an agent, by its name."""

    kind: str = Field(description="person or agent.")
    name: str


class WspProgramSubmitProgramAnswer(BaseModel):
    """``POST /wsp/submissions`` (``api/v1/endpoints/wsp_runs.py:submit_program``): the queued
    run of a hand-written program, scored like an editor's."""

    run_id: str
    request_sha256: str
    status: str
    program_sha256: str
    author: WspSubmissionAuthor


class WspRunCancelRunAnswer(BaseModel):
    """``POST /wsp/runs/{id}/cancel`` (``api/v1/endpoints/wsp_runs.py:cancel_run``)."""

    run_id: str
    status: str
    stop_reason: str | None


# -------------------------------------------------------------------------------- re-verdicts
class WspReverdictNotReevaluated(BaseModel):
    """One ``not_reevaluated`` item (``wsp/verdict.py:reconclude``): a rule the stored evidence
    cannot carry, and why (it needs a scorer window)."""

    rule: str
    why: str


class WspReverdictDocument(BaseModel):
    """A re-verdict (``wsp/reverdict.py:compute``/``record``; 016 FTASKS 30.8): a run's stored
    verdict concluded again under today's decision rules. ``recorded`` false is a preview."""

    reverdict_id: str | None = Field(description="wspr_...; null in a preview.")
    recorded: bool
    run_id: str
    candidate_id: str
    verdict_id: str = Field(description="The stored verdict whose readings were re-read.")
    supersedes: str = Field(
        description="The record this one supersedes: the latest earlier re-verdict, else the "
        "verdict itself. Nothing is overwritten."
    )
    original_value: str
    previous_value: str = Field(description="The latest recorded value before this one.")
    value: str
    moved: bool = Field(description="value differs from previous_value.")
    reasons: list[str]
    mixed_guards: list[str]
    unregistered: list[str]
    guards: list[dict[str, JsonValue]] = free_form("the frozen guards, each with its status")
    retention: dict[str, JsonValue] = free_form("L_ret, its component, tau_ret and components")
    rules: dict[str, JsonValue] = free_form("the rule settings the value was concluded under")
    evidence: dict[str, JsonValue] = free_form("the stored verdict the readings came from")
    not_reevaluated: list[WspReverdictNotReevaluated]
    out_of_scope_moves: list[str] | None = may_be_absent()
    requested_by: str | None
    approved_as: str | None = Field(
        description="The approval this record was made under (an agent's moved value), or null."
    )
    created_at: str | None


class WspRunListReverdictsAnswer(BaseModel):
    """``GET /wsp/runs/{id}/reverdicts`` (``api/v1/endpoints/wsp_runs.py:list_reverdicts``)."""

    items: list[WspReverdictDocument]
    count: int


# ------------------------------------------------------------------------------------- the pool
class WspPoolWorker(BaseModel):
    """One ``workers`` item (``wsp/pool.py:pool_document``)."""

    index: int
    state: str
    worker_state: str
    run_id: str | None
    boot_id: str | None
    read_at: str


class WspPoolQueuedByEndpoint(BaseModel):
    """One ``queued_by_endpoint`` item (``wsp/pool.py:pool_document``)."""

    endpoint_id: str
    queued: int


class WspPoolSharedBaseUrl(BaseModel):
    """One ``shared_base_urls`` item (``wsp/pool.py:pool_document``): active runs on one server."""

    base_url: str
    endpoint_ids: list[str]
    run_ids: list[str]


class WspPoolGetPoolAnswer(BaseModel):
    """``GET /wsp/pool`` (``wsp/pool.py:pool_document``)."""

    pool_size: int
    maximum: int
    effective: int
    busy: int
    idle: int
    restarting: int
    not_answering: int
    workers: list[WspPoolWorker]
    queued_by_endpoint: list[WspPoolQueuedByEndpoint]
    queued_without_endpoint: int
    shared_base_urls: list[WspPoolSharedBaseUrl]


# ------------------------------------------------------------------------------- the runs list
class WspRunFailure(BaseModel):
    """A run's ``failure`` (``wsp/runs.py:intake``, ``wsp/dispatch.py``): its cause."""

    code: str
    message: str


class WspRunUsage(BaseModel):
    """A run row's ``usage`` (``api/v1/endpoints/wsp_runs.py:_usage``)."""

    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


class WspRunMetered(BaseModel):
    """A run row's ``metered`` (``wsp/runs.py:metered_totals``): cost and cache totals."""

    cost_usd: float
    cache_read_tokens: int | None
    cache_write_tokens: int | None


class WspRunCompactBudget(BaseModel):
    """One ``progress.budgets`` item of a run row (``wsp/progress.py:compact``)."""

    name: str
    spent: float | None
    cap: float | None
    fraction: float | None
    estimate: bool


class WspRunCompactProgress(BaseModel):
    """A live run row's ``progress`` (``wsp/progress.py:compact``)."""

    elapsed_s: float
    clock_from: str
    worker_state: str | None
    heartbeat_age_s: float | None
    calls: int
    refused: int
    tokens: int
    cost_usd: float
    last_call_at: str | None
    queue_position: int | None
    budgets: list[WspRunCompactBudget]


class WspRunTimeSplit(BaseModel):
    """Gap 9 (2026-12-18): where a session's seconds went (``wsp.runs.time_split_of``)."""

    editor_s: float = Field(description="Seconds in editor requests.")
    programs_s: float = Field(
        description="Seconds running programs (every test, the submit's two runs, the final rerun)."
    )
    measure_s: float = Field(
        description="Seconds in measurements during the turns (forward-pass tools; a "
        "test_program's measuring part)."
    )
    session_s: float = Field(description="The session's seconds up to its result.")
    submitted_measured: bool | None = Field(
        description="Whether the submitted weights were measured at the end; null when the "
        "session wrote no such line (nothing was submitted to measure)."
    )
    submitted_measure_s: float | None = Field(description="Seconds that measurement took.")
    submitted_reason: str | None = Field(
        description="Why they were not measured: no_time or failed; null when measured."
    )
    submitted_left_s: float | None = Field(
        description="With no_time: the seconds left before the worker's deadline."
    )
    submitted_needed_s: float | None = Field(
        description="With no_time: the seconds the measurement was estimated to need."
    )


class WspRunA2Flag(BaseModel):
    """A2 (FR-018.28): one solver or optimiser call the post-run scan found."""

    where: str = Field(description="cell N or program: the code it was found in.")
    call: str = Field(
        description="The call: lstsq, solve, pinv, inv, tensorsolve, tensorinv or an optimiser."
    )
    line: int = Field(description="Its line in that code, 1-based.")


class WspRunA2Scan(BaseModel):
    """A2 (FR-018.28): the post-run AST scan of every cell and program."""

    sources: int = Field(description="How many code sources were read.")
    flagged: list[WspRunA2Flag] = Field(description="Every solver or optimiser call found.")
    blind_spot: str = Field(
        description=(
            "elementwise_hand_written_solve: a solve written out by hand elementwise is not seen."
        )
    )


class WspRunA2Fitting(BaseModel):
    """A2 (FR-018.28): the fitting mode, the solves run and refused, and the post-run scan."""

    mode: str | None = Field(
        description="no_fitting or closed_form_only; null for a request frozen before A2."
    )
    solves: int = Field(description="Closed-form solves that ran in Python cells.")
    refused: int = Field(description="Solves the mode refused (wsp_fitting_refused).")
    scan: WspRunA2Scan = Field(description="The post-run scan of the editor's code.")


class WspRunA2Submission(BaseModel):
    """One ``a2.submissions[]`` row (016 FR-016.56; ``wsp.submissions.summary``)."""

    order: int
    kind: str = Field(description="submit or checkpoint.")
    label: str | None
    patch_sha256: str | None = Field(description="Null when the candidate carries no patch.")
    changed_entries: int
    practice_gain: float | None = Field(
        description="Practice-validation AUROC minus the parent's; null when one class."
    )
    update_norm: float | None = Field(description="||delta||_2 over the edited tensors.")
    admissible: bool
    reason: str | None = Field(
        description="Why not admissible (a refusal code, or why the patch is not a candidate)."
    )
    editor_pick: bool
    kept: bool


class WspRunA2(BaseModel):
    """A2 (D29-D35, 2026-12-13; FR-018.26 to .28, .33): the editing loop's record of a session
    (``wsp.a2.a2_of``). miForge's own, not wsp-run/v1."""

    evaluations_used: int = Field(description="Scored practice evaluations run (N_eval used).")
    evaluations_budget: int = Field(description="N_eval, as frozen.")
    candidates: int = Field(
        description="Candidates kept (every submit and labelled checkpoint), under submissions/."
    )
    editor_pick: int | None = Field(
        description="The editor's own pick: its last submission's order (miForge chooses the "
        "run's candidate)."
    )
    never_evaluated: list[int] = Field(
        description="Orders of submissions never scored by a practice evaluation (flagged)."
    )
    abstained: bool = Field(
        description="True when the session submitted nothing admissible (the run "
        "then stops abstained; before migration 0054 it was stored as submitted)."
    )
    kept: int | None = may_be_absent(
        description="The order of the candidate miForge kept as the run's result "
        "(largest practice-validation gain, then smaller update norm, then earlier order); null "
        "when nothing was admissible. Absent on runs taken in before 016 task 31.5."
    )
    submissions: list[WspRunA2Submission] | None = may_be_absent(
        description="Every kept candidate, verified at intake: its practice gain, "
        "update norm, whether admissible (and why not), the editor's pick and the kept one."
    )
    transcript_chained: bool = Field(
        description="True when the transcript is hash-chained and verified at intake."
    )
    limits: dict[str, float] = Field(
        description="The per-action limits enforced: cell_time_s, tool_chars, malformed_retries."
    )
    fitting: WspRunA2Fitting


class WspRunRow(BaseModel):
    """One run row (``api/v1/endpoints/wsp_runs.py:list_runs``): miForge's own, not wsp-run/v1."""

    run_id: str
    status: str
    kind: str
    mode: str
    caller: str
    caller_ref: str | None
    endpoint_id: str | None
    stop_reason: str | None
    outcome: str | None
    outcome_reason: str | None
    practice_device: WspRescoreMeasureDevice | None = Field(
        description="2026-12-27: where the practice check (practice AUROC against the parent) "
        "ran: a card by UUID, or cpu when no card was free; null when none ran."
    )
    created_at: str
    provider: str
    provider_version: str
    failure: WspRunFailure | None
    usage: WspRunUsage
    started_at: str | None
    finished_at: str | None
    action_protocol: str | None
    handoffs: int | None
    refused_turns: int | None
    kernel_restarts: int | None
    thinking: str | None
    thinking_tokens: int | None
    output_cap: str
    reasoning_turns: int | None
    repeated_turns: int | None
    paging: str | None
    pages_out: int | None
    recalls: int | None
    ledger_rows: int | None
    peak_prompt_tokens: int | None
    reasoning_returned: bool | None
    forward_passes_used: int | None
    window_tokens: int | None
    window_source: str | None
    window_reported_tokens: int | None
    output_ceiling_tokens: int | None
    output_ceiling_lowered: bool | None
    window_warnings: list[str]
    editor_wait_since: str | None = Field(
        description=(
            "When the run began waiting for its editor model (the driver's claim read no window: "
            "a miServer endpoint with no model resident, or a server that gave no answer); a "
            "queued run with it set is waiting now, and fails editor_not_resident after "
            "WSP_EDITOR_RESIDENT_WAIT_S. Kept after the wait ends; null on a run that never "
            "waited. Added in revision 5 (debt D3, 2026-11-28)."
        )
    )
    metered: WspRunMetered
    time_split: WspRunTimeSplit | None = Field(
        default=None,
        description=(
            "Where the session's seconds went (editor, programs, measurements) and whether its "
            "submitted weights were measured, with the time left and needed when they were not; "
            "null on a run taken in before revision 26 (gap 9, 2026-12-18) or with no result."
        ),
    )
    a2: WspRunA2 | None = Field(
        default=None,
        description=(
            "The editing loop's record (A2, 2026-12-13): N_eval used, the candidates and the "
            "editor's pick, never-evaluated submissions, fitting mode and scan, the chained "
            "transcript; null on a run taken in before A2 or with no result."
        ),
    )
    progress: WspRunCompactProgress | None


class WspRunListRunsAnswer(BaseModel):
    """``GET /wsp/runs`` (``api/v1/endpoints/wsp_runs.py:list_runs``), newest first."""

    runs: list[WspRunRow]


# --------------------------------------------------------------------------- live progress
class WspRunProgressWorker(BaseModel):
    """``worker`` of a run's progress (``wsp/progress.py:progress_of``): the last heartbeat."""

    state: str | None
    elapsed_s: int | None
    last_heartbeat_at: str | None
    heartbeat_age_s: float | None


class WspRunProgressMetered(BaseModel):
    """``metered`` of a run's progress (``wsp/progress.py:_metered``, ``run_progress``)."""

    calls: int
    refused: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    last_call_at: str | None
    tokens: int
    cache_read_tokens: int | None
    cache_write_tokens: int | None


class WspRunProgressInFlight(BaseModel):
    """``in_flight`` of a run's progress (``wsp/progress.py:_open``): the open reservation."""

    worst_case_tokens: int
    worst_case_usd: float
    since: str


class WspRunProgressBudget(BaseModel):
    """One ``budgets`` item of a run's progress (``wsp/progress.py:_budget``)."""

    name: str
    unit: str
    spent: float | None
    cap: float | None
    fraction: float | None
    estimate: bool


class WspRunProgressQueue(BaseModel):
    """``queue`` of a queued run's progress (``wsp/progress.py:progress_of``)."""

    position: int
    queued: int
    active_run_id: str | None


class WspRunGetProgressAnswer(BaseModel):
    """``GET /wsp/runs/{id}/progress`` (``wsp/progress.py:run_progress``): live or final."""

    run_id: str
    status: str
    live: bool
    now: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    clock_from: str
    elapsed_s: float
    outcome_reason: str | None
    practice_device: WspRescoreMeasureDevice | None = Field(
        description="2026-12-27: where the practice check (practice AUROC against the parent) "
        "ran: a card by UUID, or cpu when no card was free; null when none ran."
    )
    window_tokens: int | None
    window_source: str | None
    window_reported_tokens: int | None
    output_ceiling_tokens: int | None
    output_ceiling_lowered: bool | None
    window_warnings: list[str]
    editor_wait_since: str | None = Field(
        description=(
            "When the run began waiting for its editor model (null: it never waited); a queued "
            "run with it set is waiting now. As the list row's (revision 5, debt D3)."
        )
    )
    time_split: WspRunTimeSplit | None = Field(
        default=None,
        description="As the list row's (revision 26, gap 9): null until the result is in.",
    )
    a2: WspRunA2 | None = Field(
        default=None,
        description="As the list row's (A2, revision 27, placeholder): null before an A2 result.",
    )
    worker: WspRunProgressWorker | None
    metered: WspRunProgressMetered
    in_flight: WspRunProgressInFlight | None
    budgets: list[WspRunProgressBudget]
    queue: WspRunProgressQueue | None


# --------------------------------------------------------------------------- the call timeline
class WspRunCall(BaseModel):
    """One ``calls`` item (``wsp/progress.py:run_calls``): counts and codes only, never text."""

    seq: int
    at: str
    outcome: str | None
    http_status: int | None
    latency_ms: int | None
    finish_reason: str | None
    refusal_code: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cache_read_tokens: int | None
    cache_write_tokens: int | None


class WspRunGetCallsAnswer(BaseModel):
    """``GET /wsp/runs/{id}/calls`` (``wsp/progress.py:run_calls``), oldest first."""

    run_id: str
    status: str
    live: bool
    calls: list[WspRunCall]
    more: bool


# ------------------------------------------------------------------------------ the transcript
class WspRunGetTranscriptAnswer(BaseModel):
    """``GET /wsp/runs/{id}/transcript`` (``api/v1/endpoints/wsp_runs.py:get_transcript``)."""

    run_id: str
    transcript_sha256: str | None
    entries: list[dict[str, JsonValue]] = free_form(
        "each stored transcript line, served as data: the engine's own JSON object, or "
        '{"raw": <text>} for a line that is not one'
    )
    partial: bool
    offset: int
    total: int
    next_offset: int | None
    in_progress: bool = Field(
        default=False,
        description=(
            "True while the run is running: the entries are what the worker has written so far "
            "(the header first), transcript_sha256 is null, and the line being written is left "
            "out; read again for more. False for a stored transcript. Added in revision 26 (gap "
            "8, 2026-12-18)."
        ),
    )
    live_unavailable: str | None = Field(
        default=None,
        description=(
            "Why a running run's transcript could not be read from its worker (no entries are "
            "served then), including a transcript the worker refused to read (a symlink, a "
            "hard link, over its cap); null otherwise. Added in revision 26 (gap 8, 2026-12-18)."
        ),
    )
    truncated: bool = Field(
        default=False,
        description=(
            "True when a running run's transcript is longer than one live read carries (its "
            "first 8 MiB): the entries are its start, and the rest is served once the run ends. "
            "False for a stored transcript. Added in revision 26 (review, 2026-12-18)."
        ),
    )


# -------------------------------------------------------------------------------- the programs
class WspProgramGetProgramAnswer(BaseModel):
    """``GET /wsp/programs/{sha}`` (``api/v1/endpoints/wsp_runs.py:get_program``): data only."""

    program_sha256: str
    first_run_id: str
    bytes: int
    created_at: str
    source: str
    reruns: list[str]
