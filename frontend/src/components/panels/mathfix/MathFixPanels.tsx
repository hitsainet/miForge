/**
 * ENH-018 feature 028's interface (FR-028.32, FTDD section 8): the re-run list, the thresholds
 * table, a merge's parity figure, an adapter's initialisation, and a WSP verdict's guarded
 * comparisons. Every number shown for an artifact computed before the corrections (a null
 * `math_fix_version`) carries the pre-fix label (`preFixLabel`).
 *
 * Each read is injected (`load`), so a test asserts what was asked and what was shown.
 */
import { useEffect, useState, type ReactNode } from 'react';
import { Card } from '@/components/common/Card';
import { FailureNotice } from '@/components/common/FailureNotice';
import type { ApiResult } from '@/api/client';
import type { ApiFailure } from '@/api/errors';
import {
  fetchMerges,
  fetchRerunList,
  fetchThresholds,
  PRE_FIX_LABEL,
  preFixLabel,
  type MergeListing,
  type RerunListAnswer,
  type ThresholdsAnswer,
} from '@/api/mathFix';

function useRead<T>(
  load: () => Promise<ApiResult<T>>,
  key: string,
): {
  readonly value: T | null;
  readonly failure: ApiFailure | null;
} {
  const [state, setState] = useState<{ value: T | null; failure: ApiFailure | null }>({
    value: null,
    failure: null,
  });
  useEffect(() => {
    let live = true;
    void load().then((result) => {
      if (!live) return;
      setState(
        result.ok
          ? { value: result.value, failure: null }
          : { value: null, failure: result.failure },
      );
    });
    return () => {
      live = false;
    };
    // `key` names the question; `load` is stable per mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return state;
}

/** The pre-fix label beside a number, or nothing for a labelled artifact. */
export function PreFixMark({ label }: { readonly label: string | null }): ReactNode {
  if (label === null) return null;
  return (
    <span className="ml-1 text-hint text-amber" data-testid="pre-fix-label">
      ({label})
    </span>
  );
}

/* ------------------------------------------------------------------ Re-run list (runs index) */

export function RerunListPanel({
  load = fetchRerunList,
}: {
  readonly load?: typeof fetchRerunList;
}): ReactNode {
  const read = useRead<RerunListAnswer>(load, 'rerun-list');
  const { failure } = read;
  // A malformed answer is shown as nothing rather than crashing the runs index.
  const value =
    read.value !== null &&
    Array.isArray(read.value.items) &&
    read.value.counts !== null &&
    typeof read.value.counts === 'object'
      ? read.value
      : null;
  return (
    <Card className="mb-4" data-testid="rerun-list">
      <div className="mb-1 text-heading">Re-run list</div>
      <div className="mb-2 text-hint text-dim">
        Stored results computed before the ENH-018 corrections, by the rule that selects them. Each
        is labelled &ldquo;
        {value?.computed_before === undefined
          ? PRE_FIX_LABEL
          : `computed before ${value.computed_before}`}
        &rdquo; wherever its numbers are shown.
      </div>
      {failure === null ? null : <FailureNotice failure={failure} surface="the re-run list" />}
      {value === null ? null : Object.keys(value.counts).length === 0 ? (
        <div className="text-hint text-dim" data-testid="rerun-list-empty">
          Nothing stored predates the corrections.
        </div>
      ) : (
        <>
          <ul className="flex flex-wrap gap-x-4 text-body" data-testid="rerun-list-counts">
            {Object.entries(value.counts)
              .sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
              .map(([rule, count]) => (
                <li key={rule} data-testid={`rerun-count-${rule}`}>
                  <span className="font-mono">{rule}</span>: {count}
                </li>
              ))}
          </ul>
          <ul className="mt-2 stack-y-1 text-hint" data-testid="rerun-list-items">
            {value.items.map((item) => (
              <li key={`${item.kind}:${item.id}`}>
                <span className="font-mono">{item.name}</span> ({item.kind}):{' '}
                {item.rules.map((hit) => `${hit.rule} ${hit.action} - ${hit.reason}`).join('; ')}
              </li>
            ))}
          </ul>
          {value.next === null ? null : (
            <div className="mt-1 text-hint text-dim">More items than shown here.</div>
          )}
        </>
      )}
    </Card>
  );
}

/* ------------------------------------------------------------ Thresholds and sources (settings) */

function showValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  return typeof value === 'object' ? JSON.stringify(value) : String(value);
}

export function ThresholdsTable({
  load = fetchThresholds,
}: {
  readonly load?: typeof fetchThresholds;
}): ReactNode {
  const read = useRead<ThresholdsAnswer>(load, 'thresholds');
  const { failure } = read;
  const value = read.value !== null && Array.isArray(read.value.items) ? read.value : null;
  return (
    <section className="mt-8" data-testid="thresholds">
      <h2 className="mb-1 font-semibold">Thresholds and sources</h2>
      <p className="mb-3 text-body text-dim">
        Every number that decides an outcome, where it applies, what it gates, and where it comes
        from.
      </p>
      {failure === null ? null : <FailureNotice failure={failure} surface="the thresholds" />}
      {value === null ? null : (
        <Card>
          <table className="w-full text-body" aria-label="Thresholds and sources">
            <thead>
              <tr className="text-left text-hint text-dim">
                <th>Name</th>
                <th>Value</th>
                <th>Where</th>
                <th>Gates</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {value.items.map((row) => (
                <tr key={row.name} data-testid={`threshold-${row.name}`}>
                  <td className="font-mono">{row.name}</td>
                  <td>
                    {showValue(row.value)}
                    {row.unit === null || row.unit.length === 0 ? '' : ` ${row.unit}`}
                  </td>
                  <td>{row.where}</td>
                  <td>{row.gates}</td>
                  <td>
                    {row.source.kind.replaceAll('_', ' ')}
                    {row.source.ref === null ? '' : `: ${row.source.ref}`}
                    {row.source.experiment === null ? '' : ` (experiment ${row.source.experiment})`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </section>
  );
}

/* --------------------------------------------------------------------- Merge view (adapters) */

export function MergeParity({
  adapterName,
  load = fetchMerges,
}: {
  readonly adapterName: string;
  readonly load?: typeof fetchMerges;
}): ReactNode {
  const read = useRead<MergeListing>(() => load(adapterName), adapterName);
  const { failure } = read;
  const value = read.value !== null && Array.isArray(read.value.merges) ? read.value : null;
  return (
    <div className="mt-3" data-testid="merge-parity">
      <div className="text-hint font-semibold">Merges of this adapter</div>
      {failure === null ? null : <FailureNotice failure={failure} surface="the merge record" />}
      {value === null ? null : value.merges.length === 0 ? (
        <div className="text-hint text-dim">Not merged.</div>
      ) : (
        <ul className="stack-y-1 text-hint">
          {value.merges.map((merge) => (
            <li key={merge.id} data-testid={`merge-${merge.id}`}>
              {merge.outcome}
              {merge.result_checkpoint_name === null ? '' : ` → ${merge.result_checkpoint_name}`}.
              Parity (largest logit difference):{' '}
              {merge.parity_max_abs_logit_diff === null
                ? 'not recorded'
                : merge.parity_max_abs_logit_diff.toPrecision(3)}
              , in {merge.parity_dtype ?? 'an unrecorded dtype'}
              <PreFixMark label={preFixLabel(merge)} />
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------- Adapter view: its init */

export interface AdapterInitValue {
  readonly lora_A?: unknown;
  readonly lora_B?: unknown;
  readonly library?: unknown;
}

/** The adapter's `init`, from the answer or the manifest's `adapter.init`. */
export function adapterInitOf(
  answer: Readonly<Record<string, unknown>> | null,
  manifest: Readonly<Record<string, unknown>> | null,
): AdapterInitValue | null {
  const direct = answer?.['init'];
  if (direct !== null && typeof direct === 'object') return direct as AdapterInitValue;
  const block = manifest?.['adapter'];
  if (block !== null && typeof block === 'object') {
    const init = (block as Record<string, unknown>)['init'];
    if (init !== null && typeof init === 'object') return init as AdapterInitValue;
  }
  return null;
}

export function AdapterInit({
  init,
  label,
}: {
  readonly init: AdapterInitValue | null;
  readonly label: string | null;
}): ReactNode {
  return (
    <div className="mt-3 text-hint" data-testid="adapter-init">
      <span className="font-semibold">Initialisation: </span>
      {init === null
        ? 'not recorded (written before the adapter manifest carried it)'
        : `A ${showValue(init.lora_A)}, B ${showValue(init.lora_B)}, by ${showValue(init.library)}`}
      <PreFixMark label={label} />
    </div>
  );
}

/* --------------------------------------------------------------- WSP verdict: guarded counts */

export function GuardedComparisons({
  verdict,
}: {
  readonly verdict: Readonly<Record<string, unknown>>;
}): ReactNode {
  const guarded = verdict['guarded_comparisons'];
  const rules = verdict['rules_version'];
  const hasRules = typeof rules === 'string' && rules.length > 0;
  // A verdict without `rules_version` was counted by the old rule (AUROC left out): it is a
  // pre-fix verdict, labelled so, whatever else it carries.
  const label = hasRules
    ? preFixLabel(verdict as { math_fix_version?: string | null })
    : PRE_FIX_LABEL;
  return (
    <div className="mt-1 text-hint text-dim" data-testid="wsp-verdict-guarded">
      Guarded comparisons: {typeof guarded === 'number' ? guarded : 'not recorded'}. Each is a
      comparison with the parent that can return regressed, so the more there are, the more often a
      candidate with no real change reads regressed by chance. A quoted false-alarm rate is
      conditional on how the bars were set, and multiple comparisons are recorded, not corrected.{' '}
      {hasRules ? `Rules version: ${rules as string}.` : null}
      <PreFixMark label={label} />
    </div>
  );
}
