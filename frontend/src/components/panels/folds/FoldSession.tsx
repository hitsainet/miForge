/**
 * Feature 026 (FR-026.11 to .14, FTASKS 4.x): one fold's equivalence session and its report.
 *
 * `FoldSession` reads `GET /folds/{id}` and offers "Score" on the next pending phase only (the
 * server refuses an out-of-order phase anyway). The first floor scoring carries the prompt set (the
 * minimal pairs, as JSON) and its dataset version; later phases send no body. Each phase is scored
 * only after miForge reads the inference server's state, so the operator does the phase's action
 * there first. `FoldReport` shows the concluded report: the floor, the tolerance, agreement, greedy
 * identity, non-vacuity and the control's excess. This is the UI half of the MCP tool
 * `forge_fold_equivalence_phase`.
 */
import { useCallback, useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { Callout } from '@/components/common/Callout';
import { FailureNotice } from '@/components/common/FailureNotice';
import type { ApiFailure } from '@/api/errors';
import { usePolledRead } from '@/hooks/usePolledRead';
import {
  getFold,
  runFoldPhase,
  type FoldPhase,
  type FoldPhaseBody,
  type FoldPhasePrompt,
  type FoldPhaseState,
  type FoldReportDocument,
} from '@/api/folds';

export const FOLD_SESSION_POLL_MS = 15_000;

const num = (value: number): string => value.toPrecision(4);

/** The concluded report (`fold_report.json`). */
export function FoldReport({ report }: { readonly report: FoldReportDocument }): ReactNode {
  const proven = report.verdict === 'proven';
  return (
    <div className="stack-y-2" aria-label="Fold report">
      <Callout tone={proven ? 'accent' : 'error'} title={proven ? 'Proven' : 'Failed'}>
        {proven
          ? 'The fold matched the served profile within the tolerance on every prompt, with identical greedy decodes, and the session was not vacuous.'
          : 'The fold did not prove equivalent; it is never handed on (fold_not_proven). A new session is a new fold.'}
      </Callout>
      <dl className="grid grid-cols-2 gap-x-4 text-sm">
        <dt>Noise floor</dt>
        <dd className="font-mono">{num(report.noise_floor)}</dd>
        <dt>Tolerance ({report.tolerance_multiple} x floor)</dt>
        <dd className="font-mono">{num(report.tolerance)}</dd>
        {report.minimum_tolerance != null && (
          <>
            <dt>Minimum tolerance (float noise)</dt>
            <dd className="font-mono">
              {num(report.minimum_tolerance)}
              {report.minimum_tolerance_applied
                ? ' (applied: the floor was below it)'
                : ' (not applied)'}
            </dd>
          </>
        )}
        <dt>Every prompt within tolerance</dt>
        <dd>{report.within_tolerance ? 'yes' : 'no'}</dd>
        <dt>Greedy decodes identical</dt>
        <dd>{report.greedy_identical ? 'yes' : 'no'}</dd>
        <dt>Non-vacuity (base vs reference)</dt>
        <dd className="font-mono">
          {num(report.non_vacuity)} {report.non_vacuous ? '>' : '<='} {report.non_vacuity_multiple}{' '}
          x tolerance
        </dd>
        <dt>Fold effect</dt>
        <dd className="font-mono">{num(report.fold_effect)}</dd>
        <dt>Folded control effect</dt>
        <dd className="font-mono">{num(report.control.effect)}</dd>
        <dt>Excess over the control</dt>
        <dd className="font-mono">{num(report.control_excess)}</dd>
        <dt>Prompts (k compared tokens)</dt>
        <dd className="font-mono">
          {report.positions} (k {report.k})
        </dd>
      </dl>
    </div>
  );
}

/** Parse the prompt set typed for the first floor scoring: a JSON list of {text, token_ids}. */
export function parsePrompts(text: string): FoldPhasePrompt[] | null {
  try {
    const value: unknown = JSON.parse(text);
    if (!Array.isArray(value) || value.length === 0) return null;
    const out: FoldPhasePrompt[] = [];
    for (const item of value) {
      if (item === null || typeof item !== 'object') return null;
      const row = item as Record<string, unknown>;
      if (typeof row.text !== 'string' || !Array.isArray(row.token_ids)) return null;
      if (!row.token_ids.every((t) => Number.isInteger(t))) return null;
      out.push({ text: row.text, token_ids: row.token_ids as number[] });
    }
    return out;
  } catch {
    return null;
  }
}

function nextPending(phases: readonly FoldPhaseState[]): FoldPhase | null {
  return phases.find((p) => p.state === 'pending')?.phase ?? null;
}

export function FoldSession({ foldId }: { readonly foldId: string }): ReactNode {
  const [version, setVersion] = useState(0);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [promptText, setPromptText] = useState('');
  const [datasetVersion, setDatasetVersion] = useState('');
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `version` is the re-read trigger
  const read = useCallback(() => getFold(foldId), [foldId, version]);
  const polled = usePolledRead(read, FOLD_SESSION_POLL_MS);
  const detail = polled.value;
  const phases = detail?.phases ?? [];
  const next = nextPending(phases);
  const firstScoring = next === 'floor' && (phases[0]?.scorings ?? 0) === 0;
  const prompts = firstScoring ? parsePrompts(promptText) : null;
  const ready = next !== null && (!firstScoring || prompts !== null);

  const onScore = async (phase: FoldPhase): Promise<void> => {
    const body: FoldPhaseBody | null =
      firstScoring && prompts !== null
        ? {
            prompts,
            ...(datasetVersion.trim() ? { dataset_version_id: datasetVersion.trim() } : {}),
          }
        : null;
    const result = await runFoldPhase(foldId, phase, body);
    if (result.ok) setFailure(null);
    else setFailure(result.failure);
    setVersion((n) => n + 1);
  };

  return (
    <div className="stack-y-3" aria-label="Equivalence session">
      <h3 className="font-semibold">
        Equivalence session for <span className="font-mono">{foldId}</span>
      </h3>
      {polled.failure !== null && <FailureNotice failure={polled.failure} surface="the fold" />}
      <ol className="list-decimal stack-y-1 pl-5 text-sm" aria-label="Session phases">
        {phases.map((p) => (
          <li key={p.phase}>
            <span className="font-mono">{p.phase}</span>: {p.state}
            {p.phase === 'floor' && ` (${p.scorings} of 2 scorings)`}
            {p.phase === next && (
              <Button
                className="ml-2"
                disabled={!ready}
                data-testid={`fold-phase-${p.phase}`}
                onClick={() => void onScore(p.phase)}
              >
                Score
              </Button>
            )}
          </li>
        ))}
      </ol>
      {firstScoring && (
        <div className="stack-y-2">
          <label className="block text-sm">
            Prompt set (JSON list of {'{text, token_ids}'})
            <textarea
              rows={5}
              aria-label="Prompt set"
              data-testid="fold-prompts-input"
              className="mt-1 w-full rounded-control border border-line bg-panel px-3 py-2 font-mono text-ident"
              value={promptText}
              onChange={(e) => setPromptText(e.target.value)}
            />
          </label>
          <label className="block text-sm">
            Dataset version
            <input
              aria-label="Dataset version"
              data-testid="fold-dataset-version-input"
              data-entry="id-fallback"
              data-entry-reason="the minimal pairs' version is named by the dataset app that owns it"
              className="mt-1 block w-full rounded-control border border-line bg-panel px-3 py-2 font-mono text-ident"
              value={datasetVersion}
              onChange={(e) => setDatasetVersion(e.target.value)}
            />
          </label>
        </div>
      )}
      {failure !== null && <FailureNotice failure={failure} surface="the phase" />}
      {detail?.report != null && <FoldReport report={detail.report} />}
    </div>
  );
}
