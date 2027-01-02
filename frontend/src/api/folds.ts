/**
 * Feature 026: J-Lens folds (`api/v1/endpoints/folds.py`).
 *
 * `POST /folds/plan` reads every check now (the recorded gate, the control, the lens fetched and its
 * SHA-256 checked, the base's identity, foldability) and changes nothing. `POST /folds` writes the
 * fold and its folded control; an agent's request waits for the operator (`intervention_fold`).
 * `POST /folds/{id}/phases/{phase}` scores one equivalence phase (the server's state is read first)
 * and `GET /folds/{id}` returns the session's phase states and, once concluded, the report.
 */
import { apiGet, apiPost, type ApiResult } from './client';
import { V1 } from './v1';

/** The base is a checkpoint by name OR a pack version (D-026-P1: the pack's newest run
 * checkpoint), never both. */
export interface FoldRequestBody {
  readonly base_checkpoint?: string;
  readonly pack_id?: string;
  readonly lens_slug: string;
  readonly intervention_record_id: string;
  readonly profile_id: string;
}

export interface FoldRefusal {
  readonly code: string;
  readonly message: string;
  readonly details: Readonly<Record<string, unknown>>;
}

export interface FoldPhaseStep {
  readonly phase: string;
  readonly needs: string;
  readonly action: string;
}

export interface FoldLensCheck {
  readonly state: 'verified' | 'refused' | 'not_needed';
  readonly code: string | null;
  readonly repo_id: string | null;
  readonly filename: string | null;
  readonly revision: string | null;
  readonly sha256: string | null;
}

export interface FoldPlan {
  readonly foldable: boolean;
  readonly refusals: readonly FoldRefusal[];
  readonly conditions: readonly string[];
  readonly primitive: string | null;
  readonly equivalence_plan: readonly FoldPhaseStep[];
  readonly lens: FoldLensCheck;
  readonly base_checkpoint: string;
  readonly base_weights_sha256: string;
  readonly pack_id: string | null;
}

export interface FoldRecord {
  readonly id: string;
  readonly checkpoint_name: string | null;
  readonly base_checkpoint_name: string;
  readonly profile_id: string;
  readonly lens_sha256: string;
  readonly primitive: string;
  readonly role: 'fold' | 'control';
  readonly control_of: string | null;
  readonly outcome: 'written' | 'refused' | 'interrupted';
  readonly refusal_code: string | null;
  readonly equivalence: 'unproven' | 'proven' | 'failed';
  readonly pack_id: string | null;
  readonly created_at: string | null;
}

export interface FoldAccepted {
  readonly status: 'accepted';
  readonly fold_id: string;
  readonly task_id: string | null;
  readonly equivalence: 'unproven';
}

export const planFold = (body: FoldRequestBody): Promise<ApiResult<FoldPlan>> =>
  apiPost<FoldPlan>(`${V1}/folds/plan`, body);

export const requestFold = (body: FoldRequestBody): Promise<ApiResult<FoldAccepted>> =>
  apiPost<FoldAccepted>(`${V1}/folds`, body);

export const listFolds = (): Promise<
  ApiResult<{ readonly folds: readonly FoldRecord[]; readonly count: number }>
> => apiGet(`${V1}/folds`, { query: { role: 'fold', limit: 100 } });

export type FoldPhase = 'floor' | 'reference' | 'candidate' | 'candidate_control' | 'non_vacuity';

export const FOLD_PHASES: readonly FoldPhase[] = [
  'floor',
  'reference',
  'candidate',
  'candidate_control',
  'non_vacuity',
];

export interface FoldPhaseState {
  readonly phase: FoldPhase;
  readonly state: 'done' | 'pending';
  readonly scorings: number;
}

export interface FoldPromptAgreement {
  readonly index: number;
  readonly max_difference: number;
  readonly within_tolerance: boolean;
  readonly greedy_identical: boolean;
  readonly k: number;
}

export interface FoldReportDocument {
  readonly fold_id: string;
  readonly verdict: 'proven' | 'failed';
  readonly noise_floor: number;
  readonly tolerance: number;
  readonly tolerance_multiple: number;
  /** The float-noise minimum (D-026-T1); absent on a report written before it. */
  readonly minimum_tolerance?: number | null;
  /** True when the minimum, not tolerance_multiple x the floor, set the tolerance. */
  readonly minimum_tolerance_applied?: boolean | null;
  readonly non_vacuity: number;
  readonly non_vacuity_multiple: number;
  readonly non_vacuous: boolean;
  readonly within_tolerance: boolean;
  readonly greedy_identical: boolean;
  readonly fold_effect: number;
  readonly control: { readonly effect: number; readonly disagreement: number };
  readonly control_excess: number;
  readonly k: number;
  readonly positions: number;
  readonly prompts: readonly FoldPromptAgreement[];
  readonly dataset_version_id: string | null;
  readonly report_sha256?: string | null;
}

export interface FoldDetail extends FoldRecord {
  readonly phases: readonly FoldPhaseState[];
  readonly report: FoldReportDocument | null;
}

export interface FoldPhasePrompt {
  readonly text: string;
  readonly token_ids: readonly number[];
}

export interface FoldPhaseBody {
  readonly prompts?: readonly FoldPhasePrompt[];
  readonly dataset_version_id?: string;
}

export interface FoldPhaseResult {
  readonly fold_id: string;
  readonly phase: FoldPhase;
  readonly scores_sha256: string;
  readonly prompts: number;
  readonly phases: readonly FoldPhaseState[];
  readonly equivalence: 'unproven' | 'proven' | 'failed';
  readonly report: FoldReportDocument | null;
}

export const getFold = (foldId: string): Promise<ApiResult<FoldDetail>> =>
  apiGet<FoldDetail>(`${V1}/folds/${encodeURIComponent(foldId)}`);

export const runFoldPhase = (
  foldId: string,
  phase: FoldPhase,
  body: FoldPhaseBody | null,
): Promise<ApiResult<FoldPhaseResult>> =>
  apiPost<FoldPhaseResult>(
    `${V1}/folds/${encodeURIComponent(foldId)}/phases/${phase}`,
    body ?? undefined,
  );

/** A folded checkpoint's equivalence mark on the checkpoint and tree answers (FR-026.14). */
export type FoldEquivalence = 'proven' | 'unproven' | 'failed' | 'control';

/** The wire value, or `null` for anything this screen does not know (never read as a pass). */
export function asFoldEquivalence(value: unknown): FoldEquivalence | null {
  return value === 'proven' || value === 'unproven' || value === 'failed' || value === 'control'
    ? value
    : null;
}
