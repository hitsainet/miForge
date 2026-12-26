/**
 * Read-only records the MCP server serves, read here so the UI shows the same answers (operator
 * rule 2026-11-29: every operator capability is in both the UI and the MCP server). Each is
 * rendered as text by `common/Records.tsx`; none changes anything.
 */
import { apiGet, type ApiResult } from './client';
import { RUN_PATH } from './runs';
import { V1 } from './v1';

type RecordAnswer = Readonly<Record<string, unknown>>;

/** `forge_health`'s twin. Health sits outside the version prefix, at `/api/health`. */
export const fetchHealth = (): Promise<ApiResult<RecordAnswer>> => apiGet<RecordAnswer>('/health');

export const listRefreshModes = (): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${V1}/refresh-modes`);

export const listApprovalActions = (): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${V1}/approvals/actions`);

export const fetchApproval = (approvalId: string): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${V1}/approvals/${encodeURIComponent(approvalId)}`);

export const fetchMidataworksStatus = (): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${V1}/midataworks/status`);

export const listMidataworksAvailableParts = (): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${V1}/midataworks/available-parts`);

export const fetchPart = (partId: string): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${V1}/parts/${encodeURIComponent(partId)}`);

/** The purge log: one tombstone per permanent delete. */
export const listPurges = (): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${V1}/purges`);

export const fetchRunReview = (runId: string): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${RUN_PATH(runId)}/review`);

export const fetchScoresAtStep = (runId: string, step: string): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${RUN_PATH(runId)}/scores/${encodeURIComponent(step)}`);

export const fetchBatch = (runId: string, batchSha256: string): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${RUN_PATH(runId)}/batches/${encodeURIComponent(batchSha256)}`);

export const fetchCheckpointLineage = (
  runId: string,
  step: string,
): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(`${RUN_PATH(runId)}/checkpoints/${encodeURIComponent(step)}/lineage`);

/** The pack document by value, read as JSON (the download link is `packExportUrl`). */
export const fetchPackExport = (
  packId: string,
  version: string,
): Promise<ApiResult<RecordAnswer>> =>
  apiGet<RecordAnswer>(
    `${V1}/packs/${encodeURIComponent(packId)}/versions/${encodeURIComponent(version)}/export`,
  );
