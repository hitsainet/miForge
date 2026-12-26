/**
 * `GET /api/v1/runs/{id}/watchlist-scores` (feature 027): the run's watchlist scores per concept.
 * The same route `forge_get_watchlist_scores` reads (UI and MCP parity).
 */
import { apiGet, type ApiResult } from './client';
import { V1 } from './v1';

/** One concept's score at one boundary (`WatchlistScorePoint`). */
export interface WatchlistScorePoint {
  readonly step: number;
  readonly score: number;
  readonly n: number;
  /** False after the first optimizer step: the lens describes the weights it was fitted on. */
  readonly lens_fresh: boolean;
  readonly lens_check: string;
  /** An ad-hoc score (Evaluate now): charted and marked, never read by a stop condition. */
  readonly out_of_cadence: boolean;
  readonly freshness_sentence: string | null;
}

export interface WatchlistConceptSeries {
  readonly concept_index: number;
  readonly concept: string;
  readonly scale: string;
  readonly points: readonly WatchlistScorePoint[];
}

export interface WatchlistRefusal {
  readonly code: string;
  readonly message: string;
}

export interface WatchlistPin {
  readonly watchlist: string;
  readonly handoff_id: string;
  readonly definition_id: string;
  readonly aggregation: string;
  readonly layers: readonly number[];
  readonly lens_slug: string;
  readonly watchlist_sha256: string;
  readonly lens_sha256: string;
}

/** The run definition's `watchlist_limit` (2026-12-24, defect 5): the bound the run stops on. */
export interface WatchlistLimitBound {
  readonly concept: string;
  /** The scored series it names; null when none matches yet. */
  readonly concept_index: number | null;
  readonly bound: number;
  /** `above` or `below`: the side of the bound that stops the run. */
  readonly direction: string;
  readonly consecutive_boundaries: number | null;
}

/** `RunWatchlistScoresAnswer`. */
export interface RunWatchlistScores {
  readonly run_id: string;
  readonly pin: WatchlistPin | null;
  readonly refused: WatchlistRefusal | null;
  readonly concepts: readonly WatchlistConceptSeries[];
  /** The sentence the legend carries for hollow (stale-lens) points. */
  readonly legend: string;
  /** Null (or absent, from an older backend) when the run has no `watchlist_limit`. */
  readonly limit?: WatchlistLimitBound | null;
}

export const watchlistScoresPath = (runId: string): string =>
  `${V1}/runs/${encodeURIComponent(runId)}/watchlist-scores`;

export const fetchWatchlistScores = (runId: string): Promise<ApiResult<RunWatchlistScores>> =>
  apiGet<RunWatchlistScores>(watchlistScoresPath(runId));
