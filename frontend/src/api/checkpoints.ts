/**
 * F5's checkpoint surface, consumed (FR-009.11, .17, .31).
 *
 * `fetchRunCheckpoints` is what `SavePointMarks` is fed from: **the steps where a checkpoint
 * exists**, never a cadence. An out-of-cadence save (`POST .../checkpoints` requests one at
 * the next step boundary) would be invisible to a `step % save_every` computation, and a
 * cadence step whose save failed would be marked as though it had succeeded - the dangerous
 * direction. That is mutation **M11**, and the reason this module exposes no `save_every`.
 */
import { apiGet, apiPost, type ApiResult } from './client';
import { V1 } from './v1';
import type { CheckpointRow, RunCheckpoints } from '@/types/run';

export const fetchRunCheckpoints = (runId: string): Promise<ApiResult<RunCheckpoints>> =>
  apiGet<RunCheckpoints>(`${V1}/runs/${encodeURIComponent(runId)}/checkpoints`);

export interface CheckpointListing {
  readonly checkpoints: readonly CheckpointRow[];
  readonly count: number;
  readonly total: number;
}

export const fetchCheckpoints = (
  options: { readonly runId?: string; readonly domain?: string; readonly limit?: number } = {},
): Promise<ApiResult<CheckpointListing>> =>
  apiGet<CheckpointListing>(`${V1}/checkpoints`, {
    query: { run_id: options.runId, domain: options.domain, limit: options.limit },
  });

/**
 * One checkpoint's manifest **as written on disk**, plus the labelled provider join.
 *
 * Read from disk because the manifest is the authority (ADR-004); the endpoint's own
 * docstring says the index is not consulted for this answer at all. That is what makes
 * FR-009.17's "every key present is rendered" meaningful - the view is looking at the
 * artifact, not at a projection of it.
 */
export interface CheckpointManifestResponse {
  readonly run_id: string;
  readonly step: number;
  readonly manifest: Readonly<Record<string, unknown>>;
  readonly manifest_sha256: string;
  readonly provider_sources: Readonly<Record<string, unknown>>;
  /** Feature 024: which weights these are; read with `asWeightsIdentity`. */
  readonly weights_identity?: unknown;
  /** Feature 026 (FR-026.14): the fold mark; read with `asFoldEquivalence`. */
  readonly fold_equivalence?: unknown;
}

/**
 * A 2xx whose `manifest` is not an object is a BROKEN CONTRACT, returned as `malformed` -
 * never handed to the view. The view's empty state is `null`; an `undefined` or an array
 * slipped past it and threw inside a render, which unmounted the WHOLE app to a blank page
 * (found 2026-10-18 by a CI Playwright run: `Cannot read properties of undefined (reading
 * 'kind')`, the run view going blank after its curves had painted).
 */
export const fetchCheckpointManifest = async (
  runId: string,
  step: number,
): Promise<ApiResult<CheckpointManifestResponse>> => {
  const result = await apiGet<CheckpointManifestResponse>(
    `${V1}/runs/${encodeURIComponent(runId)}/checkpoints/${step}`,
  );
  if (!result.ok) return result;
  const manifest: unknown = (result.value as { manifest?: unknown } | null)?.manifest;
  if (typeof manifest !== 'object' || manifest === null || Array.isArray(manifest)) {
    return {
      ok: false,
      failure: {
        kind: 'malformed',
        status: 200,
        reason: 'a checkpoint response carried no manifest object',
        body: JSON.stringify(result.value ?? null).slice(0, 2000),
      },
    };
  }
  return result;
};

/** F5's branch. The tree links to it; F9 defines no capability of its own (FR-009.31). */
export const branchFromCheckpoint = (
  runId: string,
  step: number,
  body: { readonly run_id: string },
): Promise<ApiResult<BranchPlan>> =>
  apiPost<BranchPlan>(`${V1}/runs/${encodeURIComponent(runId)}/checkpoints/${step}/branch`, body);

/**
 * `POST .../branch`'s answer (`CheckpointBranchRunAnswer`): a PLAN only. Nothing is defined or
 * started; the branch is defined as a new run with `model_source.resume_from` (FR-PW4-5).
 */
export interface BranchPlan {
  readonly plan: {
    /** The new run's id, as the branch request named it. */
    readonly run_id: string;
    readonly source_run_id: string;
    readonly step: number;
    readonly name: string;
    /** The checkpoint the branch starts from. */
    readonly parent: string;
    readonly base_model: string;
    readonly is_branch: boolean;
    readonly weights_sha256: string;
    readonly optimizer: { readonly state: string; readonly reason: string };
    readonly steps_with_trainer_state: readonly number[];
    readonly config_hash_changed: {
      readonly configured: string | null;
      readonly recorded: string | null;
    } | null;
  };
}

/** `POST .../verify`'s 200 (`CheckpointVerifyCheckpointAnswer`); a mismatch is a refusal. */
export interface CheckpointVerified {
  readonly run_id: string;
  readonly step: number;
  readonly match: boolean;
  readonly expected: string;
  readonly actual: string;
}

/**
 * Recompute a checkpoint's `weights_sha256` over its bytes (FR-PW4-6). No body. A mismatch is
 * refused `checkpoint_hash_mismatch` naming both digests, and the manifest is never repaired.
 */
export const verifyCheckpoint = (
  runId: string,
  step: number,
): Promise<ApiResult<CheckpointVerified>> =>
  apiPost<CheckpointVerified>(`${V1}/runs/${encodeURIComponent(runId)}/checkpoints/${step}/verify`);

/**
 * `POST /runs/{id}/continue` with `submit: true` - **submit** a continue of an attached run
 * (D52, F11 FTASKS 18.0). The backend refuses by name when the served model is not the
 * checkpoint (`resume_served_model_mismatch`, inside `run_definition_invalid`'s failure list)
 * and names the operator action; this module reports it unchanged.
 */
export interface ContinueSubmitted {
  readonly submitted: true;
  readonly run_status: string;
  readonly plan: {
    readonly step: number;
    readonly name: string;
    readonly optimizer: { readonly state: string; readonly reason: string };
  };
  readonly resume: {
    readonly superseded_steps: { readonly first: number; readonly last: number } | null;
  };
}

export const submitContinue = (
  runId: string,
  options: { readonly step?: number } = {},
): Promise<ApiResult<ContinueSubmitted>> =>
  apiPost<ContinueSubmitted>(`${V1}/runs/${encodeURIComponent(runId)}/continue`, {
    ...(options.step === undefined ? {} : { step: options.step }),
    submit: true,
  });

/** `POST /runs/{id}/checkpoints`'s 202 (`CheckpointRequestCheckpointAnswer`). */
export interface SaveRequested {
  readonly run_id: string;
  readonly accepted: boolean;
  readonly pending_save: {
    readonly run_id: string;
    readonly requested_at: string;
    /** More than 1: this request collapsed into a save already pending (E-12). */
    readonly request_count: number;
  };
}

/** Save now: a save at the next step boundary (FR-PW4-2). No body. */
export const requestSave = (runId: string): Promise<ApiResult<SaveRequested>> =>
  apiPost<SaveRequested>(`${V1}/runs/${encodeURIComponent(runId)}/checkpoints`);

/** `POST /runs/{id}/continue`'s plan (200, `ContinuePlanAnswer`): nothing is submitted. */
export interface ContinuePlan {
  readonly run_status: string;
  readonly plan: {
    readonly run_id: string;
    readonly source_run_id: string;
    readonly step: number;
    readonly name: string;
    readonly parent: string;
    readonly base_model: string;
    readonly is_branch: boolean;
    readonly weights_sha256: string;
    readonly optimizer: { readonly state: string; readonly reason: string };
    readonly steps_with_trainer_state: readonly number[];
    readonly config_hash_changed: {
      readonly configured: string | null;
      readonly recorded: string | null;
    } | null;
  };
}

/** The continue PLAN (FR-PW4-4): `submit: false`, so the backend submits nothing. */
export const planContinue = (
  runId: string,
  options: { readonly step?: number } = {},
): Promise<ApiResult<ContinuePlan>> =>
  apiPost<ContinuePlan>(`${V1}/runs/${encodeURIComponent(runId)}/continue`, {
    ...(options.step === undefined ? {} : { step: options.step }),
    submit: false,
  });

/**
 * Save a base model (a Hugging Face directory or a Hub repository) as a miForge checkpoint
 * (024 11.2). Gated on the server: an agent's request waits for the operator; the operator's
 * own click queues the save on the train queue. Exactly one of `path` and `repo` is sent.
 */
/** One save of a base model and its outcome (`GET /checkpoints/save-base/{job_id}`). */
export interface SaveBaseJob {
  readonly job_id: string;
  readonly status: 'queued' | 'running' | 'succeeded' | 'failed';
  readonly source_kind: string;
  readonly source: string;
  readonly checkpoint: string | null;
  readonly already_saved: boolean | null;
  readonly error_code: string | null;
  readonly error_message: string | null;
}

/** `POST /checkpoints/save-base`: the job (new, or the one already in flight), or an
 * `already_saved` answer naming the checkpoint (then `job_id` is null). */
export interface SaveBaseAnswer {
  readonly job_id: string | null;
  readonly save_status: SaveBaseJob['status'];
  readonly queued: boolean;
  readonly deduplicated: boolean;
  readonly already_saved: boolean;
  readonly checkpoint?: string | null;
}

export const saveBaseCheckpoint = (source: {
  readonly path?: string | undefined;
  readonly repo?: string | undefined;
  readonly revision?: string | undefined;
}): Promise<ApiResult<SaveBaseAnswer>> =>
  apiPost<SaveBaseAnswer>(`${V1}/checkpoints/save-base`, undefined, {
    query: {
      path: source.path || undefined,
      repo: source.repo || undefined,
      revision: source.revision || undefined,
    },
  });

export const fetchSaveBaseJob = (jobId: string): Promise<ApiResult<SaveBaseJob>> =>
  apiGet<SaveBaseJob>(`${V1}/checkpoints/save-base/${encodeURIComponent(jobId)}`);

export const fetchSaveBaseJobs = (
  limit = 10,
): Promise<ApiResult<{ readonly jobs: readonly SaveBaseJob[] }>> =>
  apiGet<{ readonly jobs: readonly SaveBaseJob[] }>(`${V1}/checkpoints/save-base`, {
    query: { limit },
  });

/** `POST /api/v1/reindex`'s answer: `services/reindex.py:report_payload`. */
export interface ReindexResult {
  readonly root: string;
  readonly indexed: Readonly<Record<string, number>>;
  readonly refused: readonly {
    readonly item: string;
    readonly code: string;
    readonly message: string;
  }[];
  readonly anomalies: readonly { readonly name: string; readonly anomaly: string }[];
}

/**
 * Rebuild the whole index from disk (2026-12-24, defect 2). Destructive: every checkpoint and
 * adapter row is replaced by what the manifests say. The operator's call runs at once; an agent's
 * waits for the operator (`reindex`). Refused `checkpoint_root_absent` when the root is not mounted.
 */
export const reindexAll = (): Promise<ApiResult<ReindexResult>> =>
  apiPost<ReindexResult>(`${V1}/reindex`);
