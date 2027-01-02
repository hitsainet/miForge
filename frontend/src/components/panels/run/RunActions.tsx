/**
 * The run page's three operator actions (ENH-014 PW4; FR-PW4-1, -2, -3): **Cancel run**, **Save
 * now** and **Evaluate now**. Each already had an MCP tool (`forge_cancel_run`,
 * `forge_request_save`, `forge_evaluate_now`) and no screen (sweep rows 33, 34, 39): an operator
 * could not stop a training run from the page they watch it on.
 *
 * Each action is offered only where the backend can do it - an action that can only fail is not
 * an action - and each refusal renders through `FailureNotice` with its code, never as a success.
 * The operator's own click files no approval (only an agent's `evaluate` waits for `gpu_start`).
 */
import { useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { FailureNotice } from '@/components/common/FailureNotice';
import { Select } from '@/components/common/Field';
import { formatEt } from '@/components/common/time';
import type { ApiFailure } from '@/api/errors';
import { cancelRun, type RunCancelOutcome } from '@/api/runs';
import { requestSave, type SaveRequested } from '@/api/checkpoints';
import { evaluateNow, type EvaluateNowOutcome, type EvaluationKind } from '@/api/scores';
import type { RunRecord } from '@/types/run';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';

/** The statuses a stop can land in (`stop_service.request_stop` refuses a terminal run). */
const STOPPABLE = new Set(['pending', 'running']);

/** Whether the page offers Cancel run: a live run with no stop requested yet. */
export function offersCancel(record: RunRecord): boolean {
  return STOPPABLE.has(record.status) && record.cancel_requested_at === null;
}

/** Whether the page offers Save now: a save lands at a step boundary, so only while running. */
export function offersSaveNow(record: RunRecord): boolean {
  return record.status === 'running';
}

/** Whether the page offers Evaluate now: the run has a step to evaluate. */
export function offersEvaluateNow(record: RunRecord): boolean {
  return record.status !== 'pending' && record.last_step !== null;
}

export function CancelRunAction({
  record,
  onDone,
}: {
  readonly record: RunRecord;
  readonly onDone: (outcome: RunCancelOutcome) => void;
}): ReactNode {
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  if (!offersCancel(record) && failure === null) return null;

  const act = async (): Promise<void> => {
    setBusy(true);
    const result = await cancelRun(record.run_id);
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      return;
    }
    setFailure(null);
    onDone(result.value);
  };

  return (
    <div className="flex flex-col items-end gap-2">
      {offersCancel(record) ? (
        <Button
          className="text-red"
          disabled={busy}
          onClick={() => void act()}
          title="Ask the worker to stop this run. It stops at the next step boundary; saved checkpoints stay."
          data-testid="run-cancel-action"
        >
          {busy ? 'Cancelling…' : 'Cancel run'}
        </Button>
      ) : null}
      {failure === null ? null : (
        <FailureNotice
          failure={failure}
          surface="the cancel request"
          data-testid="run-cancel-failure"
        />
      )}
    </div>
  );
}

export function SaveNowAction({ record }: { readonly record: RunRecord }): ReactNode {
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [saved, setSaved] = useState<SaveRequested | null>(null);
  if (!offersSaveNow(record)) return null;

  const act = async (): Promise<void> => {
    setBusy(true);
    const result = await requestSave(record.run_id);
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      setSaved(null);
      return;
    }
    setFailure(null);
    setSaved(result.value);
  };

  return (
    <div className="flex flex-col items-end gap-2">
      <Button
        disabled={busy}
        onClick={() => void act()}
        title="Save a checkpoint at the next step boundary, outside the save cadence"
        data-testid="run-save-now"
      >
        {busy ? 'Requesting…' : 'Save now'}
      </Button>
      {saved === null ? null : (
        <span className="text-hint text-dim" data-testid="run-save-pending">
          {saved.pending_save.request_count > 1
            ? `A save was already pending (requested ${formatEt(saved.pending_save.requested_at)}); this request joins it.`
            : `Save requested ${formatEt(saved.pending_save.requested_at)}; it lands at the next step boundary.`}
        </span>
      )}
      {failure === null ? null : <FailureNotice failure={failure} surface="the save request" />}
    </div>
  );
}

const KIND_CHOICES: Readonly<Record<string, readonly EvaluationKind[]>> = {
  both: ['test', 'retention'],
  test: ['test'],
  retention: ['retention'],
};

export function EvaluateNowAction({
  record,
  onDone,
}: {
  readonly record: RunRecord;
  readonly onDone: (outcome: EvaluateNowOutcome) => void;
}): ReactNode {
  // Kept in this browser like every other entry on a screen (task 13.0's rule).
  const choice = usePersistentState<string>(DRAFT_KEYS.evaluateKinds, 'both', {
    version: 1,
    decode: (data) => (typeof data === 'string' && data in KIND_CHOICES ? data : null),
  });
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [done, setDone] = useState<EvaluateNowOutcome | null>(null);
  if (!offersEvaluateNow(record)) return null;

  const act = async (): Promise<void> => {
    setBusy(true);
    const result = await evaluateNow(
      record.run_id,
      KIND_CHOICES[choice.value] ?? ['test', 'retention'],
    );
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      setDone(null);
      return;
    }
    setFailure(null);
    setDone(result.value);
    onDone(result.value);
  };

  return (
    <div className="flex flex-col items-end gap-2">
      <div className="flex items-center gap-2">
        <Select
          aria-label="What to evaluate"
          closedEnum="the kinds evaluate_now scores: test and retention"
          placeholder="What to evaluate"
          options={[
            { value: 'both', label: 'Test and retention' },
            { value: 'test', label: 'Test only' },
            { value: 'retention', label: 'Retention only' },
          ]}
          value={choice.value}
          onChange={(event) => choice.set(event.target.value)}
          data-testid="run-evaluate-kinds"
        />
        <Button
          disabled={busy}
          onClick={() => void act()}
          title="Score the run now against its pinned provider. Recorded out of cadence, so it never joins the curves' step series."
          data-testid="run-evaluate-now"
        >
          {busy ? 'Evaluating…' : 'Evaluate now'}
        </Button>
      </div>
      {done === null ? null : (
        <span className="text-hint text-dim" data-testid="run-evaluate-done">
          Evaluated at step {done.step}, out of cadence.
        </span>
      )}
      {done?.watchlist == null ? null : (
        <span className="text-hint text-dim" data-testid="run-evaluate-watchlist">
          {done.watchlist.status === 'pending'
            ? 'Watchlist: requested. The run scores it at its next boundary, marked ad hoc on the watchlist chart.'
            : `Watchlist not scored (${done.watchlist.refused?.code ?? 'refused'}): ${done.watchlist.refused?.message ?? ''}`}
        </span>
      )}
      {failure === null ? null : <FailureNotice failure={failure} surface="the evaluation" />}
    </div>
  );
}
