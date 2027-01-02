/**
 * F4's score series (FR-009.10, .12, .13, .14).
 *
 * The response carries `provider_discontinuities` - **the steps at which the instrument
 * changed** - computed server-side from each row's `provider_discontinuity` flag. The curve
 * breaks there rather than joining two providers' numbers into one line (F4 FR-004.10,
 * FR-009.13); joining them is mutation **M18**. It also carries `exposure_window_steps`,
 * which is why a retention floor is a measurement with a lag rather than a guarantee.
 */
import { apiGet, apiPost, type ApiResult } from './client';
import { V1 } from './v1';
import type { ScoreSeries } from '@/types/run';

export const fetchScores = (runId: string): Promise<ApiResult<ScoreSeries>> =>
  apiGet<ScoreSeries>(`${V1}/runs/${encodeURIComponent(runId)}/scores`);

/** The kinds `POST /runs/{id}/evaluate` scores (`scoring.py::evaluate_now`). */
export type EvaluationKind = 'test' | 'retention';

/**
 * The watchlist half of `POST /runs/{id}/evaluate` (`WatchlistAdHoc`, 027 FR-027.9). The API
 * never holds the run's weights: `pending` means the request is recorded and the worker scores at
 * its next boundary (stored out of cadence); `refused` says why it will not be scored.
 */
export interface WatchlistAdHoc {
  readonly scored: boolean;
  readonly status: 'pending' | 'refused' | string;
  readonly requested_at: string | null;
  readonly refused: { readonly code: string; readonly message: string } | null;
}

/** `POST /runs/{id}/evaluate`'s 200 (`ScoreEvaluateNowAnswer`). */
export interface EvaluateNowOutcome {
  readonly run_id: string;
  readonly step: number;
  readonly out_of_cadence: boolean;
  readonly evaluation: unknown;
  /** Null when the run has no watchlist. */
  readonly watchlist?: WatchlistAdHoc | null;
}

/**
 * Evaluate now, out of cadence, against the run's pinned provider (FR-PW4-3). The body is
 * exactly `{kinds}` as chosen; the operator's own call files no approval (an agent's waits for
 * `gpu_start`).
 */
export const evaluateNow = (
  runId: string,
  kinds: readonly EvaluationKind[],
): Promise<ApiResult<EvaluateNowOutcome>> =>
  apiPost<EvaluateNowOutcome>(`${V1}/runs/${encodeURIComponent(runId)}/evaluate`, {
    kinds: [...kinds],
  });
