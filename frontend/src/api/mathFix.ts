/**
 * ENH-018 feature 028 reads (FTDD section 5): the re-run list, the thresholds table and the
 * merge record with its parity figure. Each answer shape is the backend's
 * (`schemas/answers_runs.py:RerunListAnswer`, `answers_runtypes.py:AdapterListMergesAnswer`;
 * `GET /api/v1/thresholds` per FTDD section 5).
 */
import { apiGet, type ApiResult } from './client';
import { V1 } from './v1';

export interface RerunRuleHit {
  readonly rule: string;
  readonly finding_ids: readonly string[];
  readonly reason: string;
  readonly action: string;
}

export interface RerunListItem {
  readonly kind: string;
  readonly id: string;
  readonly name: string;
  readonly rules: readonly RerunRuleHit[];
  readonly computed_before: string;
}

export interface RerunListAnswer {
  readonly items: readonly RerunListItem[];
  readonly next: string | null;
  readonly counts: Readonly<Record<string, number>>;
  readonly computed_before: string;
}

export const RERUN_LIST_PATH = `${V1}/rerun-list`;

export const fetchRerunList = (): Promise<ApiResult<RerunListAnswer>> =>
  apiGet<RerunListAnswer>(RERUN_LIST_PATH);

export interface ThresholdSource {
  /** paper, operator, convention, measured, to_be_measured or not_a_gate. */
  readonly kind: string;
  readonly ref: string | null;
  readonly experiment: string | null;
}

export interface ThresholdRow {
  readonly name: string;
  readonly value: unknown;
  readonly unit: string | null;
  readonly where: string;
  readonly gates: string;
  readonly source: ThresholdSource;
}

export interface ThresholdsAnswer {
  readonly items: readonly ThresholdRow[];
}

export const THRESHOLDS_PATH = `${V1}/thresholds`;

export const fetchThresholds = (): Promise<ApiResult<ThresholdsAnswer>> =>
  apiGet<ThresholdsAnswer>(THRESHOLDS_PATH);

export interface MergeRecord {
  readonly id: number;
  readonly adapter_name: string;
  readonly adapter_step: number;
  readonly base_checkpoint_name: string;
  readonly result_checkpoint_name: string | null;
  readonly outcome: string;
  readonly refusal_code: string | null;
  readonly created_at: string;
  readonly math_fix_version: string | null;
  readonly computed_before_label: string | null;
  readonly parity_max_abs_logit_diff: number | null;
  readonly parity_dtype: string | null;
}

export interface MergeListing {
  readonly merges: readonly MergeRecord[];
  readonly count: number;
}

export const MERGES_PATH = `${V1}/merges`;

export const fetchMerges = (adapterName: string): Promise<ApiResult<MergeListing>> =>
  apiGet<MergeListing>(MERGES_PATH, { query: { adapter_name: adapterName } });

/**
 * The label every number from a pre-fix artifact carries (FTDD section 8): the server's own
 * `computed_before_label` when it sent one, else this text for a row whose `math_fix_version`
 * is null. A labelled row (a version present) gets none.
 */
export const PRE_FIX_LABEL = 'computed before ENH-018 fix 028';

export function preFixLabel(row: {
  readonly math_fix_version?: string | null;
  readonly computed_before_label?: string | null;
}): string | null {
  if (typeof row.computed_before_label === 'string' && row.computed_before_label.length > 0) {
    return row.computed_before_label;
  }
  if (row.math_fix_version === null) return PRE_FIX_LABEL;
  return null;
}
