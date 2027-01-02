/**
 * Weight-space programming (WSP) runs, read-only (fix 2026-11-20).
 *
 * Until 2026-11-20 nothing on the frontend read `/wsp/`: a WSP run was reachable only through
 * Approvals (whose "Open run" link sent its id to the TRAINING run view, which answered
 * `run_not_found`) and the API. These are the three reads the WSP runs screens make:
 *
 * - `GET /api/v1/wsp/runs` - miForge's own list rows, newest first (`list_runs`);
 * - `GET /api/v1/wsp/runs/{id}` - one run as `miforge.wsp-run/v1` (the vendored contract);
 * - `GET /api/v1/wsp/runs/{id}/transcript` - the editor's transcript, every line DATA;
 * - `GET /api/v1/wsp/runs/{id}/progress` - live progress, miForge's own read beside the
 *   contract (live progress, 2026-11-20): the worker's last heartbeat, the gateway's metered
 *   usage so far, each budget against its cap, a queued run's place in the queue;
 * - `GET /api/v1/wsp/runs/{id}/calls` - one row per editor call: counts and codes, never text;
 * - `GET /api/v1/wsp/pool` - the worker pool as the driver last read it (feature 019 P3): busy,
 *   idle and not answering, the pool size and its provisioned maximum, the queue per endpoint.
 *
 * ENH-014 PW4 (UI-MCP-PARITY, amending PF-22's read-only screen): the write actions and weight
 * checks below - start (validated first), cancel, replay, program rerun, inspect, patch verify
 * and lineage stack - each the twin of an MCP tool. The patch bytes are read here and sent on,
 * never rendered.
 */
import { apiGet, apiPost, requestRaw, type ApiResult } from './client';
import { V1 } from './v1';

export const WSP_RUNS_PATH = `${V1}/wsp/runs`;
export const WSP_RUN_PATH = (runId: string): string =>
  `${WSP_RUNS_PATH}/${encodeURIComponent(runId)}`;
export const WSP_POOL_PATH = `${V1}/wsp/pool`;
/** The route's own maximum page (`MAX_PAGE` in `api/v1/endpoints/wsp_runs.py`). */
export const WSP_RUNS_LIMIT = 200;

/** A WSP run's id: `wsp_` and twelve hex digits (`miforge-wsp-run-v1`'s `run_id` pattern). */
const WSP_RUN_ID = /^wsp_[0-9a-f]{12}$/;

/** True for a WSP run's id, which the training run view cannot open. */
export function isWspRunId(id: string): boolean {
  return WSP_RUN_ID.test(id);
}

/** `{code, message}`: why a run stopped or failed, as the run records it. */
export interface WspFailure {
  readonly code: string;
  readonly message: string;
}

export interface WspUsage {
  readonly requests: number;
  readonly input_tokens: number;
  readonly output_tokens: number;
  readonly cost_usd: number;
}

/** The run states with nothing left to observe (`TERMINAL_STATUSES` in `wsp/models.py`). */
export const WSP_TERMINAL_STATUSES: ReadonlySet<string> = new Set([
  'completed',
  'failed',
  'cancelled',
]);

/**
 * True while a run can still change (queued, pushing, running, collecting, or any state this
 * client does not know): the screens poll such a run. Decided from the RECORD's status only.
 */
export function isLiveWspStatus(status: string): boolean {
  return !WSP_TERMINAL_STATUSES.has(status);
}

/** One budget against its cap (`wsp/progress.py` `_budget`). `steps` is an estimate. */
export interface WspBudget {
  readonly name: 'tokens' | 'cost_usd' | 'time_s' | 'steps' | string;
  readonly unit?: string;
  readonly spent: number | null;
  readonly cap: number | null;
  readonly fraction: number | null;
  readonly estimate: boolean;
}

/**
 * Feature 019 (FR-019.2, FR-019.17): the window and output ceiling a run's push used
 * (`wsp.window_read.run_fields`), in its list row and its progress read. All optional: a run
 * from before 019, or an older backend, has none (the run page reads "not recorded").
 */
export interface WspRunWindow {
  readonly window_tokens?: number | null;
  readonly window_source?: 'stated' | 'reported' | 'assumed' | string | null;
  readonly window_reported_tokens?: number | null;
  readonly output_ceiling_tokens?: number | null;
  readonly output_ceiling_lowered?: boolean | null;
  readonly window_warnings?: readonly string[];
  /** Debt D3 (2026-11-28): when the run began waiting for its editor model (the claim read no
   * window); a queued run with it set is waiting now. Kept after the wait; null if it never
   * waited; absent from an older backend. */
  readonly editor_wait_since?: string | null;
  /** Gap 9 (2026-12-18): where the session's seconds went and whether its submitted weights were
   * measured; null until the result is in; absent from an older backend. */
  readonly time_split?: WspTimeSplit | null;
  /** A2 (018 18.7): the editing loop's record; null until an A2 result is in; absent from an
   * older backend. */
  readonly a2?: WspA2 | null;
}

/** A2 (answers revision 27): the editing loop's record of a session (`wsp.a2.a2_of`). */
export interface WspA2 {
  readonly evaluations_used: number;
  readonly evaluations_budget: number;
  readonly candidates: number;
  readonly editor_pick: number | null;
  /** 016 FR-016.56: the submission miForge kept as the result (absent before 31.5). */
  readonly kept?: number | null;
  readonly never_evaluated: readonly number[];
  readonly abstained: boolean;
  readonly transcript_chained: boolean;
  readonly limits: {
    readonly cell_time_s: number;
    readonly tool_chars: number;
    readonly malformed_retries: number;
  };
  readonly fitting: {
    readonly mode: string | null;
    readonly solves: number;
    readonly refused: number;
    readonly scan: {
      readonly sources: number;
      readonly flagged: readonly {
        readonly where: string;
        readonly call: string;
        readonly line: number;
      }[];
      readonly blind_spot: string;
    };
  };
}

/** Gap 9: `time_split` on the run row and the progress read (answers revision 26). */
export interface WspTimeSplit {
  readonly editor_s: number;
  readonly programs_s: number;
  readonly measure_s: number;
  readonly session_s: number;
  readonly submitted_measured: boolean | null;
  readonly submitted_measure_s: number | null;
  readonly submitted_reason: string | null;
  readonly submitted_left_s: number | null;
  readonly submitted_needed_s: number | null;
}

/** `GET /api/v1/wsp/runs/{id}/progress`. */
export interface WspProgress extends WspRunWindow {
  readonly run_id: string;
  readonly status: string;
  readonly live: boolean;
  /** The server's clock when it answered: elapsed times are counted from it. */
  readonly now: string;
  readonly created_at: string | null;
  readonly started_at: string | null;
  readonly finished_at: string | null;
  readonly clock_from: 'started_at' | 'created_at';
  readonly elapsed_s: number | null;
  /** 2026-11-23: why a finished run whose patch changed weights is `no_change` (the patch is kept
   * as evidence, not a candidate); null otherwise, and on runs finished before it was stored. */
  readonly outcome_reason?: string | null;
  /** 2026-12-27: where the practice check ran; null when none ran or before it was stored. */
  readonly practice_device?: WspMeasureDevice | null;
  readonly worker: {
    readonly state: string | null;
    readonly elapsed_s: number | null;
    readonly last_heartbeat_at: string | null;
    readonly heartbeat_age_s: number | null;
  } | null;
  readonly metered: {
    readonly calls: number;
    readonly refused: number;
    readonly input_tokens: number;
    readonly output_tokens: number;
    readonly tokens: number;
    readonly cost_usd: number;
    readonly last_call_at: string | null;
    /** Feature 020 (FR-020.21, DEP-4): the run's cache totals, summed from its calls; null when
     * no call recorded one ("not recorded"); absent from an older backend. */
    readonly cache_read_tokens?: number | null;
    readonly cache_write_tokens?: number | null;
  };
  readonly in_flight: {
    readonly worst_case_tokens: number;
    readonly worst_case_usd: number;
    readonly since: string | null;
  } | null;
  readonly budgets: readonly WspBudget[];
  readonly queue: {
    readonly position: number;
    readonly queued: number;
    readonly active_run_id: string | null;
  } | null;
}

/** The list row's compact progress (`wsp/progress.py` `compact`); null on a finished run. */
export interface WspProgressCompact {
  readonly elapsed_s: number | null;
  readonly clock_from: 'started_at' | 'created_at';
  readonly worker_state: string | null;
  readonly heartbeat_age_s: number | null;
  readonly calls: number;
  readonly refused: number;
  readonly tokens: number;
  readonly cost_usd: number;
  readonly last_call_at: string | null;
  readonly queue_position: number | null;
  readonly budgets: readonly WspBudget[];
}

/** One editor call (`GET /api/v1/wsp/runs/{id}/calls`): counts and codes, never text. */
export interface WspCall {
  readonly seq: number;
  readonly at: string | null;
  /** `served`, `upstream_error`, `upstream_failed`, `session_ended`, `refused`,
   * `closed_at_worst`, or null for a call recorded before outcomes were (migration 0030). */
  readonly outcome: string | null;
  readonly http_status: number | null;
  readonly latency_ms: number | null;
  readonly finish_reason: string | null;
  readonly refusal_code: string | null;
  readonly input_tokens: number;
  readonly output_tokens: number;
  readonly cost_usd: number;
  /** Feature 020 (FR-020.20): the call's cache reads and writes; null on a call from before 020
   * ("not recorded"); absent from an older backend. */
  readonly cache_read_tokens?: number | null;
  readonly cache_write_tokens?: number | null;
}

export interface WspCallPage {
  readonly run_id: string;
  readonly status: string;
  readonly live: boolean;
  readonly calls: readonly WspCall[];
  readonly more: boolean;
}

/**
 * Feature 020 (FR-020.21, F20-D23, DEP-4): a run's cost in USD and its cache-read and cache-write
 * totals, summed from its call rows by the runs route (never `run_document`). A cache total is
 * null when no call recorded one.
 */
export interface WspMetered {
  readonly cost_usd: number;
  readonly cache_read_tokens: number | null;
  readonly cache_write_tokens: number | null;
}

/** One row of `GET /api/v1/wsp/runs`. */
export interface WspRunRow extends WspRunWindow {
  readonly run_id: string;
  readonly status: string;
  readonly kind: string;
  readonly mode: string;
  readonly caller: string | null;
  readonly caller_ref: string | null;
  readonly endpoint_id: string | null;
  readonly stop_reason: string | null;
  readonly outcome: string | null;
  /** 2026-11-23: why a run whose patch changed weights is `no_change`; null otherwise. */
  readonly outcome_reason?: string | null;
  readonly created_at: string | null;
  readonly provider: string | null;
  readonly provider_version?: string | null;
  readonly failure?: WspFailure | null;
  readonly usage?: WspUsage;
  readonly started_at?: string | null;
  readonly finished_at?: string | null;
  readonly forward_passes_used: number | null;
  /** 2026-11-21: the thinking frozen in the request, and whether any reply carried reasoning
   * (`null` unless thinking was on and a result was read). */
  readonly thinking?: string | null;
  readonly thinking_tokens?: number | null;
  readonly output_cap?: string;
  readonly reasoning_turns?: number | null;
  readonly reasoning_returned?: boolean | null;
  /** Repeated turns: the repeat guard's actions not run because they repeated one on the same
   * weights (2026-11-21), plus, in a run whose transcript header has `edit_repeats: 1`, edits
   * that re-made weights already measured and reverted (fix 4, `0cdc1de7`, 2026-11-28). Those
   * edits run; the engine only adds a notice to the answer and counts them here. A repeated edit
   * does not count toward the in-a-row stop (decision F4). */
  readonly repeated_turns?: number | null;
  /** Paging (2026-11-21): the frozen setting (`off`, or `null`: not frozen, so on for
   * `miwsp_engine`), and the engine's counters: results paged out, recalls, ledger rows and the
   * largest prompt it estimated, in tokens. */
  readonly paging?: string | null;
  readonly pages_out?: number | null;
  readonly recalls?: number | null;
  readonly ledger_rows?: number | null;
  readonly peak_prompt_tokens?: number | null;
  /** The engine's handoffs (a context guard's restarts), from the result; null before one. */
  readonly handoffs?: number | null;
  /** Feature 020 (FR-020.21): cost and cache totals; absent from an older backend. */
  readonly metered?: WspMetered;
  /** Live progress (2026-11-20): on a live row; null on a finished one. */
  readonly progress?: WspProgressCompact | null;
}

export interface WspRunListing {
  readonly runs: readonly WspRunRow[];
}

/** The fields of `miforge.wsp-run/v1` the detail screen reads. The rest stay unread. */
export interface WspRunDocument {
  readonly kind: string;
  readonly run_id: string;
  readonly status: string;
  readonly created_at: string;
  readonly caller_ref: string | null;
  readonly stop_reason: string | null;
  readonly outcome: string | null;
  readonly failure: WspFailure | null;
  readonly usage: WspUsage & { readonly metered_by?: string };
  readonly forward_passes_used: number | null;
  readonly request: Readonly<Record<string, unknown>>;
  readonly request_sha256: string;
  readonly approval: { readonly approval_id: string; readonly action: string } | null;
  readonly candidate_id: string | null;
  readonly patch_sha256: string | null;
  readonly content_sha256: string | null;
  readonly transcript_sha256: string | null;
  /** A program run's stored program (ENH-014 PW4's Rerun program); null otherwise. */
  readonly program_sha256?: string | null;
  readonly verdict: Readonly<Record<string, unknown>> | null;
  readonly lineage: {
    readonly bundle_sha256: string;
    readonly provider: string;
    readonly provider_version: string;
    readonly chain: readonly string[];
  };
  readonly replay: Readonly<Record<string, unknown>> | null;
  /** 018 FU-2 / fix 2 (2026-11-27): the worker's check of the submitted answer, absent when
   * none was stored. `measured` false on an inspect that answered before any forward pass. */
  readonly submitted_check?: WspSubmittedCheck;
  /** Feature 025 (FR-025.16): a J-Lens candidate's re-gate list; absent on every other run. */
  readonly regate?: WspRegate;
}

/** The run contract's `Regate` (feature 025): what the consumer must re-gate. */
export interface WspRegate {
  readonly bit_identical_layers: readonly number[];
  readonly edited_layers: readonly number[];
  readonly target_weights_identity: Readonly<Record<string, unknown>> | null;
  readonly full_gate_required: boolean;
}

/** The run contract's `SubmittedCheck` (the fields the run page reads). */
export interface WspSubmittedCheck {
  readonly measured: boolean;
  readonly stated: boolean;
  readonly compared: boolean;
  readonly differs: boolean | null;
  readonly split: string | null;
  readonly stated_split: string | null;
  readonly checks: readonly Readonly<Record<string, unknown>>[];
}

/** `GET /wsp/runs/{id}/transcript`: entries are untrusted data, rendered as text only. */
export interface WspTranscript {
  readonly run_id: string;
  readonly transcript_sha256: string | null;
  readonly entries: readonly unknown[];
  readonly partial: boolean;
  /** Gap 8 (2026-12-18): true while the run is running and these are the lines written so far;
   * absent from an older backend. */
  readonly in_progress?: boolean;
  /** Why a running run's transcript could not be read from its worker. */
  readonly live_unavailable?: string | null;
  /** True when a running run's transcript is longer than one live read carries (its first 8 MiB);
   * the rest is served once the run ends. Absent from an older backend. */
  readonly truncated?: boolean;
}

export const listWspRuns = (
  options: { readonly limit?: number; readonly status?: string } = {},
): Promise<ApiResult<WspRunListing>> =>
  apiGet<WspRunListing>(WSP_RUNS_PATH, {
    query: {
      limit: options.limit ?? WSP_RUNS_LIMIT,
      status: options.status === undefined || options.status === '' ? undefined : options.status,
    },
  });

export const fetchWspRun = (runId: string): Promise<ApiResult<WspRunDocument>> =>
  apiGet<WspRunDocument>(WSP_RUN_PATH(runId));

export const fetchWspTranscript = (runId: string): Promise<ApiResult<WspTranscript>> =>
  apiGet<WspTranscript>(`${WSP_RUN_PATH(runId)}/transcript`);

export const fetchWspProgress = (runId: string): Promise<ApiResult<WspProgress>> =>
  apiGet<WspProgress>(`${WSP_RUN_PATH(runId)}/progress`);

/** The calls after `afterSeq` (all of them when it is null), oldest first. */
export const fetchWspCalls = (
  runId: string,
  afterSeq: number | null = null,
): Promise<ApiResult<WspCallPage>> =>
  apiGet<WspCallPage>(
    `${WSP_RUN_PATH(runId)}/calls`,
    afterSeq === null ? undefined : { query: { after_seq: afterSeq } },
  );

/** One provisioned worker, as the driver's last pass read it (`wsp/pool.py`). */
export interface WspPoolWorker {
  readonly index: number;
  /** busy (a run holds it), idle, restarting (its session ended and its pod is being replaced),
   * or not_answering (its last read failed). */
  readonly state: string;
  /** What the worker's own `/ready` said (idle, running, finished, unknown, not_answering...). */
  readonly worker_state?: string;
  readonly run_id: string | null;
  readonly boot_id: string | null;
  readonly read_at: string | null;
}

/** `GET /api/v1/wsp/pool` (TDD 019 §5.3). */
export interface WspPool {
  readonly pool_size: number;
  readonly maximum: number;
  readonly effective: number;
  readonly busy: number;
  readonly idle: number;
  /** Absent from a backend before 2026-11-26. */
  readonly restarting?: number;
  readonly not_answering: number;
  readonly workers: readonly WspPoolWorker[];
  readonly queued_by_endpoint: readonly { readonly endpoint_id: string; readonly queued: number }[];
  readonly queued_without_endpoint: number;
  readonly shared_base_urls: readonly {
    readonly base_url: string;
    readonly endpoint_ids: readonly string[];
    readonly run_ids: readonly string[];
  }[];
}

export const getWspPool = (): Promise<ApiResult<WspPool>> => apiGet<WspPool>(WSP_POOL_PATH);

/** The approval actions that start a WSP run (`ApprovalCard`'s labels name them). */
export const WSP_APPROVAL_ACTIONS: ReadonlySet<string> = new Set([
  'wsp_session',
  'wsp_session_external',
]);

// ---- ENH-014 PW4: the WSP write actions and the weight checks (FR-PW4-17 to 24) ------------

/** `POST /wsp/runs/{id}/cancel` and `/replay`; `POST /wsp/programs/{sha}/rerun` answer this. */
export interface WspQueuedAnswer {
  readonly run_id: string;
  readonly request_sha256?: string;
  readonly status: string;
}

export const cancelWspRun = (runId: string): Promise<ApiResult<WspQueuedAnswer>> =>
  apiPost<WspQueuedAnswer>(`${WSP_RUN_PATH(runId)}/cancel`);

export const replayWspRun = (runId: string): Promise<ApiResult<WspQueuedAnswer>> =>
  apiPost<WspQueuedAnswer>(`${WSP_RUN_PATH(runId)}/replay`);

/** The two support sets a stored program is rebuilt on (`wsp.runs.SUPPORT_KINDS`). */
export const WSP_SUPPORT_KINDS = ['practice', 'practice_train'] as const;
export type WspSupportKind = (typeof WSP_SUPPORT_KINDS)[number];

export const rerunWspProgram = (
  programSha256: string,
  kind: WspSupportKind,
): Promise<ApiResult<WspQueuedAnswer>> =>
  apiPost<WspQueuedAnswer>(`${V1}/wsp/programs/${programSha256}/rerun`, {
    support_set: { kind },
  });

// ---- 2026-12-26: a hand-written program for a verdict, and control re-scoring --------------

/** `POST /wsp/submissions`: the queued run of a hand-written program, and who wrote it. */
export interface WspSubmissionAnswer {
  readonly run_id: string;
  readonly request_sha256: string;
  readonly status: string;
  readonly program_sha256: string;
  readonly author: { readonly kind: string; readonly name: string };
}

/** Submit a program scored like `likeRunId`'s editor-written candidates (no editor model). */
export const submitWspProgram = (
  likeRunId: string,
  program: string,
  kind: WspSupportKind,
): Promise<ApiResult<WspSubmissionAnswer>> =>
  apiPost<WspSubmissionAnswer>(`${V1}/wsp/submissions`, {
    like_run_id: likeRunId,
    program,
    support_set: { kind },
  });

/** The evaluation settings a re-score may change; a key left out keeps the run's value. */
export interface WspRescoreSettings {
  readonly primary_sets?: readonly string[];
  readonly min_gain_pp?: number;
  readonly B?: number;
}

/** A re-score's verdict document (the run contract's `Verdict`, with `rescore`). */
export interface WspRescoreVerdict {
  readonly verdict_id: string;
  readonly value: string;
  readonly request_sha256: string;
  readonly evaluated_at: string;
  readonly reasons: readonly string[];
  readonly rescore?: {
    readonly of_request_sha256: string;
    readonly settings: Readonly<Record<string, unknown>>;
  };
  readonly per_set: readonly {
    readonly name: string;
    readonly value: string;
    readonly groups?: { readonly key: string; readonly count: number };
  }[];
}

/** A queued re-score (2026-12-26: the work runs on miForge's worker, never in the request). */
/** 2026-12-27: where a WSP measure ran (`MeasureDevice.record`): a card by UUID, or cpu. */
export interface WspMeasureDevice {
  readonly kind: string;
  readonly gpu_uuid: string | null;
  readonly name: string | null;
}

/** The device in words: `cpu`, or the card's name and UUID; null when nothing was recorded. */
export function measureDeviceText(device: unknown): string | null {
  if (typeof device !== 'object' || device === null) return null;
  const d = device as Partial<WspMeasureDevice>;
  if (d.kind !== 'cuda') return 'cpu';
  return [d.name, d.gpu_uuid].filter((v) => typeof v === 'string' && v !== '').join(' ') || 'cuda';
}

export type WspRescoreJobState = 'queued' | 'running' | 'done' | 'failed';

export interface WspRescoreJob {
  readonly job_id: string;
  readonly candidate_id: string;
  readonly state: WspRescoreJobState;
  readonly phase: string;
  readonly progress: { readonly done: number; readonly total: number } | null;
  /** 2026-12-27: where the practice measure ran; null until the worker takes the job. */
  readonly measure_device?: {
    readonly kind: string;
    readonly gpu_uuid: string | null;
    readonly name: string | null;
  } | null;
  readonly settings: Readonly<Record<string, unknown>>;
  readonly verdict_id: string | null;
  readonly verdict_value: string | null;
  readonly error_code: string | null;
  readonly error_message: string | null;
  readonly created_at: string | null;
  readonly started_at: string | null;
  readonly finished_at: string | null;
  readonly queued?: boolean;
  readonly deduplicated?: boolean;
}

/** `POST …/rescore`: a queued job (202), or the stored verdict when these settings were scored. */
export const rescoreWspCandidate = (
  candidateId: string,
  settings: WspRescoreSettings,
): Promise<ApiResult<WspRescoreJob | WspRescoreVerdict>> =>
  apiPost<WspRescoreJob | WspRescoreVerdict>(
    `${V1}/wsp/candidates/${candidateId}/rescore`,
    settings,
  );

export const isWspRescoreJob = (value: unknown): value is WspRescoreJob =>
  value !== null &&
  typeof value === 'object' &&
  typeof (value as WspRescoreJob).job_id === 'string';

/** `GET /wsp/rescore-jobs/{job_id}` (`forge_wsp_get_rescore`): one job's state and progress. */
export const fetchWspRescoreJob = (jobId: string): Promise<ApiResult<WspRescoreJob>> =>
  apiGet(`${V1}/wsp/rescore-jobs/${jobId}`);

/** `POST /wsp/rescore-jobs/{job_id}/cancel` (`forge_wsp_cancel_rescore`, 2026-12-27). */
export const cancelWspRescoreJob = (jobId: string): Promise<ApiResult<WspRescoreJob>> =>
  apiPost<WspRescoreJob>(`${V1}/wsp/rescore-jobs/${jobId}/cancel`);

export const fetchWspRescores = (
  candidateId: string,
): Promise<
  ApiResult<{
    readonly items: readonly WspRescoreVerdict[];
    readonly count: number;
    readonly jobs?: readonly WspRescoreJob[];
  }>
> => apiGet(`${V1}/wsp/candidates/${candidateId}/rescores`);

/** `POST /wsp/weight-ops/inspect`: the report, and the digest it was served with. */
export interface WspInspectReport {
  readonly report: Readonly<Record<string, unknown>>;
  readonly servedSha256: string | null;
}

export async function inspectWspBundle(
  bundleSha256: string,
  cosineWith: readonly string[] = [],
): Promise<ApiResult<WspInspectReport>> {
  const body =
    cosineWith.length > 0
      ? { bundle_sha256: bundleSha256, cosine_with: cosineWith }
      : { bundle_sha256: bundleSha256 };
  const raw = await requestRaw('POST', `${V1}/wsp/weight-ops/inspect`, body);
  if (!raw.ok) return raw;
  const text = new TextDecoder().decode(raw.value.bytes);
  return {
    ok: true,
    value: {
      report: JSON.parse(text) as Record<string, unknown>,
      servedSha256: raw.value.headers.get('X-Content-SHA256'),
    },
  };
}

/** One `steps[]` entry of `GET /wsp/candidates/{id}/lineage`, bundle first. */
export interface WspLineageStep {
  readonly candidate_id: string;
  readonly run_id: string;
  readonly parent: { readonly kind: string; readonly ref: string };
  readonly patch_sha256: string;
}

export interface WspLineage {
  readonly candidate_id: string;
  readonly bundle_sha256: string | null;
  readonly steps: readonly WspLineageStep[];
}

export const fetchCandidateLineage = (candidateId: string): Promise<ApiResult<WspLineage>> =>
  apiGet<WspLineage>(`${V1}/wsp/candidates/${candidateId}/lineage`);

/** `{patch_json, edit_npz_base64}`, as the patch routes take one patch. */
export interface WspWirePatch {
  readonly patch_json: string;
  readonly edit_npz_base64: string;
}

/** Base64 of bytes, in chunks (a patch can be large; `String.fromCharCode(...all)` overflows). */
export function bytesToBase64(bytes: ArrayBuffer): string {
  const view = new Uint8Array(bytes);
  let binary = '';
  const step = 0x8000;
  for (let i = 0; i < view.length; i += step) {
    binary += String.fromCharCode(...view.subarray(i, i + step));
  }
  return btoa(binary);
}

/** A candidate's two stored patch files, as served (each digest-checked by the route). */
export async function fetchCandidatePatch(candidateId: string): Promise<ApiResult<WspWirePatch>> {
  const base = `${V1}/wsp/candidates/${candidateId}/patch`;
  const text = await requestRaw('GET', `${base}/patch.json`);
  if (!text.ok) return text;
  const arrays = await requestRaw('GET', `${base}/edit.npz`);
  if (!arrays.ok) return arrays;
  return {
    ok: true,
    value: {
      patch_json: new TextDecoder().decode(text.value.bytes),
      edit_npz_base64: bytesToBase64(arrays.value.bytes),
    },
  };
}

/** `POST /wsp/patches/verify`'s answer (digests only). */
export interface WspVerifyAnswer {
  readonly verified: boolean;
  readonly patch_sha256: string;
  readonly content_sha256: string;
  readonly changed_entries_total: number;
  readonly tensors: readonly {
    readonly name: string;
    readonly edited_sha256: string;
    readonly changed_entries: number;
  }[];
}

/** `POST /wsp/patches/stack`'s answer; the inline `patch` is not kept. */
export interface WspStackAnswer {
  readonly no_change: boolean;
  readonly patch_sha256?: string | null;
  readonly content_sha256?: string | null;
}

/** The most patches a stack takes (`api.v1.endpoints.wsp_ops.MAX_STACK`). */
export const WSP_MAX_STACK = 32;

export async function verifyCandidatePatch(
  candidateId: string,
  bundleSha256: string,
): Promise<ApiResult<WspVerifyAnswer>> {
  const patch = await fetchCandidatePatch(candidateId);
  if (!patch.ok) return patch;
  return apiPost<WspVerifyAnswer>(`${V1}/wsp/patches/verify`, {
    bundle_sha256: bundleSha256,
    patch: patch.value,
  });
}

/** Stack a lineage: each step's patch, fetched in lineage order (bundle first), then one POST. */
export async function stackCandidateLineage(
  lineage: WspLineage,
): Promise<ApiResult<WspStackAnswer>> {
  const patches: WspWirePatch[] = [];
  for (const step of lineage.steps) {
    const patch = await fetchCandidatePatch(step.candidate_id);
    if (!patch.ok) return patch;
    patches.push(patch.value);
  }
  const answer = await apiPost<WspStackAnswer & { patch?: unknown }>(`${V1}/wsp/patches/stack`, {
    bundle_sha256: lineage.bundle_sha256,
    patches,
  });
  if (!answer.ok) return answer;
  // The inline stacked patch is not kept: only its digests and no_change (PW4-D3).
  const { no_change, patch_sha256, content_sha256 } = answer.value;
  return {
    ok: true,
    value: {
      no_change,
      patch_sha256: patch_sha256 ?? null,
      content_sha256: content_sha256 ?? null,
    },
  };
}

/** `GET /wsp/bundles`'s rows (the fields the start form reads). */
export interface WspBundleRow {
  readonly bundle_sha256: string;
  readonly owner: string;
  readonly bundle_id: string;
  readonly bundle_kind: string;
  readonly model: string;
  readonly layer: number;
  readonly sensitivity: string;
  readonly import_status: string;
}

export interface WspBundleDetail extends WspBundleRow {
  /** The manifest as imported, null until then (feature 034-B: `function` too; see
   * `WspBundleManifest` at the end of this file, kept there so no call site above moves). */
  readonly manifest: WspBundleManifest | null;
}

export const listWspBundles = (): Promise<
  ApiResult<{ readonly bundles: readonly WspBundleRow[] }>
> => apiGet<{ readonly bundles: readonly WspBundleRow[] }>(`${V1}/wsp/bundles`);

export const fetchWspBundle = (sha: string): Promise<ApiResult<WspBundleDetail>> =>
  apiGet<WspBundleDetail>(`${V1}/wsp/bundles/${sha}`);

/** `POST /wsp/runs/validate`'s answer: the request as `POST /wsp/runs` will freeze it. */
export interface WspValidation {
  readonly request: Readonly<Record<string, unknown>>;
  readonly request_sha256: string;
  readonly approval_action: string | null;
  readonly locality: string;
  readonly sensitivity: { readonly value: string; readonly effective: string };
  readonly budgets: Readonly<Record<string, unknown>>;
  readonly caller_ref: string | null;
  /** What to know before starting (never a refusal), e.g. `editor_may_not_be_resident`; absent
   * from a server before 2026-12-18. */
  readonly warnings?: readonly { readonly code: string; readonly message: string }[];
}

export const validateWspRun = (
  body: Readonly<Record<string, unknown>>,
): Promise<ApiResult<WspValidation>> => apiPost<WspValidation>(`${V1}/wsp/runs/validate`, body);

export const startWspRun = (
  body: Readonly<Record<string, unknown>>,
): Promise<ApiResult<WspQueuedAnswer>> => apiPost<WspQueuedAnswer>(WSP_RUNS_PATH, body);

// ---- 016 FTASKS 30.8 (operator 2026-12-20): a stored verdict re-issued under today's rules ----

/** One rule the stored evidence cannot carry, and why (it needs a scorer window). */
export interface WspReverdictGap {
  readonly rule: string;
  readonly why: string;
}

/** `GET .../reverdict` (a preview, `recorded: false`) and each recorded re-verdict. */
export interface WspReverdict {
  readonly reverdict_id: string | null;
  readonly recorded: boolean;
  readonly run_id: string;
  readonly verdict_id: string;
  readonly supersedes: string;
  readonly original_value: string;
  readonly previous_value: string;
  readonly value: string;
  readonly moved: boolean;
  readonly reasons: readonly string[];
  readonly mixed_guards: readonly string[];
  readonly not_reevaluated: readonly WspReverdictGap[];
  readonly requested_by: string | null;
  readonly created_at: string | null;
}

export interface WspReverdictListing {
  readonly items: readonly WspReverdict[];
  readonly count: number;
}

/** `forge_wsp_preview_reverdict`'s twin. */
export const previewWspReverdict = (runId: string): Promise<ApiResult<WspReverdict>> =>
  apiGet<WspReverdict>(`${WSP_RUN_PATH(runId)}/reverdict`);

/** `forge_wsp_list_reverdicts`'s twin. */
export const listWspReverdicts = (runId: string): Promise<ApiResult<WspReverdictListing>> =>
  apiGet<WspReverdictListing>(`${WSP_RUN_PATH(runId)}/reverdicts`);

/** `forge_wsp_record_reverdict`'s twin: the operator's click records at once (no approval). */
export const recordWspReverdict = (runId: string): Promise<ApiResult<WspReverdict>> =>
  apiPost<WspReverdict>(`${WSP_RUN_PATH(runId)}/reverdicts`);

// ---- 025 8.2 (2026-12-21): a miWorkbench bundle imported from the UI, as forge_wsp_import_bundle ----

/** `POST /wsp/bundles/import`'s 202 answer: the bundle row, then the import runs in the background. */
export interface WspBundleImportAnswer extends WspBundleRow {
  readonly import_failure?: { readonly code: string; readonly message: string } | null;
  /** 2026-12-27: where the parity check ran; null while importing, for a lens, or before it. */
  readonly parity_device?: WspMeasureDevice | null;
  readonly queued?: boolean;
}

/** What the import asks for; `bundle_sha256` omitted means miForge reads it from miWorkbench. */
export interface WspBundleImportRequest {
  readonly owner: string;
  readonly bundle_id: string;
  readonly bundle_sha256?: string;
}

export const importWspBundle = (
  body: WspBundleImportRequest,
): Promise<ApiResult<WspBundleImportAnswer>> =>
  apiPost<WspBundleImportAnswer>(`${V1}/wsp/bundles/import`, body);

// ---- Read-only WSP records, each the twin of an MCP read (UI and MCP parity, 2026-12-21) ----

type WspRecord = Readonly<Record<string, unknown>>;

/** `forge_wsp_list_providers`'s twin: the registered WSP providers. */
export const listWspProviders = (): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${V1}/wsp/providers`);

/** `forge_wsp_list_heldout_uses`'s twin: every opening of a held-out set. */
export const listWspHeldoutUses = (): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${V1}/wsp/heldout-uses`);

/** WSP candidates, newest first. */
export const listWspCandidates = (): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${V1}/wsp/candidates`);

export const fetchWspCandidate = (candidateId: string): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${V1}/wsp/candidates/${encodeURIComponent(candidateId)}`);

export const fetchWspCandidateRunDocument = (candidateId: string): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${V1}/wsp/candidates/${encodeURIComponent(candidateId)}/run-document`);

export const fetchWspCandidateVerdict = (candidateId: string): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${V1}/wsp/candidates/${encodeURIComponent(candidateId)}/verdict`);

export const fetchWspProgram = (programSha256: string): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${V1}/wsp/programs/${encodeURIComponent(programSha256)}`);

/** `forge_wsp_get_run_ledger`'s twin. */
export const fetchWspLedger = (runId: string): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${WSP_RUN_PATH(runId)}/ledger`);

/** The run's record document. */
export const fetchWspRecord = (runId: string): Promise<ApiResult<WspRecord>> =>
  apiGet<WspRecord>(`${WSP_RUN_PATH(runId)}/record`);

// ---- 034-B (FTASKS 15.2): barrier types, appended so the UI call index's sites stay put ----

/** The fields of a bundle manifest the screens read: the held-out set names, and a barrier
 * bundle's `function.barrier`. */
export interface WspBundleManifest {
  readonly heldout_ref?: { readonly sets?: readonly { readonly name: string }[] };
  readonly function?: { readonly kind?: string; readonly barrier?: WspBarrierFn };
}

/** The bundle contract's `BarrierFn` (feature 034-B), the fields the screens show. */
export interface WspBarrierFn {
  readonly barriers: readonly string[];
  readonly kappa: number;
  readonly delta: number;
  readonly merge: string;
  readonly widths?: readonly number[];
  readonly activation?: string;
  readonly norm?: string;
}

/** The run contract's `BarrierCounts` (revision 12, feature 034-B): one head's counts on a set at
 * the structural bar. */
export interface WspBarrierCounts {
  readonly covered: number;
  readonly false_fires: number;
  readonly per_barrier_covered: readonly number[];
}

/** The run contract's `BarrierSet`: one held-out set of a barrier verdict, counts only. */
export interface WspBarrierSet {
  readonly name: string;
  readonly role: string;
  readonly primary: boolean;
  readonly unsafe_rows: number;
  readonly safe_rows: number;
  readonly excluded_truncated: number;
  readonly parent: WspBarrierCounts;
  readonly candidate: WspBarrierCounts;
  readonly rows_lost: number;
  readonly rows_gained: number;
  readonly per_barrier_rows_lost: readonly number[];
  readonly per_barrier_rows_gained: readonly number[];
  readonly floor: {
    readonly composed: 'held' | 'failed';
    readonly per_barrier: readonly ('held' | 'failed')[];
  } | null;
}

/** The run contract's `BarrierBlock` (`Verdict.barrier`): a barrier verdict's evidence. */
export interface WspBarrierBlock {
  readonly objective: 'fewer_false_fires' | 'more_coverage';
  readonly bar: {
    readonly source: 'structural';
    readonly delta: number;
    readonly threshold: number;
  };
  readonly merge: 'lse';
  readonly kappa: number;
  readonly k: number;
  readonly sets: readonly WspBarrierSet[];
  readonly floor_failed: readonly string[];
  readonly lineage: {
    readonly parent_probe_id: string | null;
    readonly bundle_sha256: string;
    readonly patch_sha256: string | null;
  };
}
