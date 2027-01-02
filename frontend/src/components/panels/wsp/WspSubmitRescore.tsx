/**
 * Two WSP run-page actions (2026-12-26), each the twin of an MCP tool:
 *
 * - **Submit a program like this run** (`forge_wsp_submit_program`, `POST /wsp/submissions`): a
 *   hand-written program, run in the same worker sandbox as an editor's and scored the same way;
 *   the run's frozen request records the operator as its author. Offered on a session or program
 *   run that edits weights (create or repair). The operator's click files no approval; an agent's
 *   call waits as `wsp_session`.
 * - **Re-score** (`forge_wsp_rescore_candidate`, `POST /wsp/candidates/{id}/rescore`): the
 *   candidate and its controls scored again with new evaluation settings, as a new verdict; the
 *   run's verdict is never replaced. The list (`forge_wsp_list_rescores`) shows each re-score
 *   with its settings and, per set, how many prompt groups its breakdown holds (D31).
 *   2026-12-26: the re-score is QUEUED on miForge's worker; the panel shows the job's state,
 *   phase and progress (`forge_wsp_get_rescore`, `GET /wsp/rescore-jobs/{id}`), polls until it
 *   is done or failed, and picks up a job still in flight after a reload.
 *   2026-12-27: a queued or running job has a Cancel button (`forge_wsp_cancel_rescore`,
 *   `POST /wsp/rescore-jobs/{id}/cancel`), and the line names the device the controls ran on.
 */
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { FailureNotice } from '@/components/common/FailureNotice';
import { Input, Select } from '@/components/common/Field';
import { MonoId } from '@/components/common/MonoId';
import { useNavigation } from '@/contexts/NavigationContext';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';
import type { ApiFailure } from '@/api/errors';
import {
  WSP_SUPPORT_KINDS,
  cancelWspRescoreJob,
  fetchWspRescoreJob,
  fetchWspRescores,
  isWspRescoreJob,
  rescoreWspCandidate,
  submitWspProgram,
  type WspRescoreJob,
  type WspRescoreSettings,
  type WspRescoreVerdict,
  type WspRunDocument,
  type WspSupportKind,
} from '@/api/wsp';

const TEMPLATE_MODES = new Set(['session', 'program']);
const EDIT_KINDS = new Set(['create', 'repair']);

const field = (run: WspRunDocument, key: string): string =>
  typeof run.request[key] === 'string' ? (run.request[key] as string) : '';

/** A submission is scored like a session or program run that edits weights. */
export const offersSubmitProgram = (run: WspRunDocument): boolean =>
  TEMPLATE_MODES.has(field(run, 'mode')) && EDIT_KINDS.has(field(run, 'kind'));

/** A probe candidate with a verdict can be re-scored (a J-Lens one has no settings to change). */
export const offersRescore = (run: WspRunDocument): boolean =>
  run.candidate_id !== null && run.verdict !== null && run.regate === undefined;

/** Who wrote a submitted program, from the frozen request; `null` for an editor's run. */
export function submittedAuthor(run: WspRunDocument): string | null {
  const author = run.request['author'];
  if (author === null || typeof author !== 'object') return null;
  const { kind, name } = author as { kind?: unknown; name?: unknown };
  if (typeof kind !== 'string' || typeof name !== 'string') return null;
  return `${name} (${kind}), hand-written: no editor model`;
}

interface SubmitDraft {
  readonly program: string;
  readonly support: WspSupportKind;
}

const decodeSubmit = (data: unknown): SubmitDraft | null => {
  if (data === null || typeof data !== 'object') return null;
  const { program, support } = data as Partial<SubmitDraft>;
  if (typeof program !== 'string') return null;
  if (support !== 'practice' && support !== 'practice_train') return null;
  return { program, support };
};

export function WspSubmitProgram({ run }: { readonly run: WspRunDocument }): ReactNode {
  const navigation = useNavigation();
  const draft = usePersistentState<SubmitDraft>(
    DRAFT_KEYS.wspSubmitProgram(run.run_id),
    { program: '', support: 'practice_train' },
    { version: 1, decode: decodeSubmit },
  );
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  if (!offersSubmitProgram(run)) return null;
  const { program, support } = draft.value;
  const submit = (): void => {
    setBusy(true);
    void submitWspProgram(run.run_id, program, support).then((result) => {
      setBusy(false);
      if (result.ok) {
        setFailure(null);
        navigation.go('wsp-run', { runId: result.value.run_id });
      } else {
        setFailure(result.failure);
      }
    });
  };
  return (
    <details className="mt-3" data-testid="wsp-submit-program">
      <summary className="cursor-pointer text-hint">Submit a program like this run</summary>
      <p className="mt-1 text-hint text-dim">
        Your own program, with no editor model: it runs twice in the same worker sandbox, on this
        run&apos;s bundle, kind, change limits, primary sets and guards, and its candidate gets a
        verdict exactly as an editor&apos;s does. The run records you as its author.
      </p>
      <label className="mt-2 flex flex-col gap-1">
        <span className="text-hint text-dim">Program (Python, program mode)</span>
        <textarea
          rows={10}
          className="font-mono"
          value={program}
          onChange={(event) => draft.set({ program: event.target.value, support })}
          data-testid="wsp-submit-program-source"
        />
      </label>
      <div className="mt-2 flex items-center gap-2">
        <Select
          aria-label="Support set for the submitted program"
          closedEnum="wsp.runs.SUPPORT_KINDS: practice, practice_train"
          placeholder="Support set"
          options={WSP_SUPPORT_KINDS.map((kind) => ({ value: kind, label: kind }))}
          value={support}
          onChange={(event) =>
            draft.set({ program, support: event.target.value as WspSupportKind })
          }
          data-testid="wsp-submit-program-support"
        />
        <Button
          disabled={busy || program.trim().length === 0}
          onClick={submit}
          title="Queue the program as a run scored like this one: no editor model, no tokens."
          data-testid="wsp-submit-program-action"
        >
          {busy ? 'Submitting…' : 'Submit program'}
        </Button>
      </div>
      {failure === null ? null : (
        <FailureNotice failure={failure} surface="the program submission" className="mt-2" />
      )}
    </details>
  );
}

interface RescoreDraft {
  readonly primarySets: string;
  readonly minGain: string;
  readonly b: string;
}

const decodeRescore = (data: unknown): RescoreDraft | null => {
  if (data === null || typeof data !== 'object') return null;
  const { primarySets, minGain, b } = data as Partial<RescoreDraft>;
  if (typeof primarySets !== 'string' || typeof minGain !== 'string' || typeof b !== 'string') {
    return null;
  }
  return { primarySets, minGain, b };
};

/** The typed settings, only the ones filled in; `null` when none is. */
export function rescoreSettings(draft: RescoreDraft): WspRescoreSettings | null {
  const out: { primary_sets?: string[]; min_gain_pp?: number; B?: number } = {};
  const sets = [...new Set(draft.primarySets.split(/[\s,]+/).filter((n) => n.length > 0))];
  if (sets.length > 0) out.primary_sets = sets;
  if (draft.minGain.trim() !== '') out.min_gain_pp = Number(draft.minGain);
  if (draft.b.trim() !== '') out.B = Number(draft.b);
  return Object.keys(out).length === 0 ? null : out;
}

/** How often a queued or running re-score is read again. */
export const RESCORE_POLL_MS = 2000;

const IN_FLIGHT = new Set(['queued', 'running']);

/** The job in one line: state, phase and counts, the verdict, or the failure. */
export function rescoreJobText(job: WspRescoreJob): string {
  const counts = job.progress === null ? '' : ` (${job.progress.done} of ${job.progress.total})`;
  const device = job.measure_device ?? null;
  const where =
    device === null
      ? ''
      : device.kind === 'cuda'
        ? ` [on ${device.name ?? device.gpu_uuid}]`
        : ' [on cpu]';
  if (job.state === 'queued') return `Queued: ${job.phase}`;
  if (job.state === 'running') return `Running: ${job.phase}${counts}${where}`;
  if (job.state === 'done')
    return `Done: verdict ${job.verdict_value ?? ''} (${job.verdict_id ?? ''})`;
  return `Failed: ${job.error_code ?? 'unknown'}: ${job.error_message ?? ''}`;
}

export function WspRescore({ run }: { readonly run: WspRunDocument }): ReactNode {
  const candidateId = run.candidate_id;
  const draft = usePersistentState<RescoreDraft>(
    candidateId === null ? null : DRAFT_KEYS.wspRescore(candidateId),
    { primarySets: '', minGain: '', b: '' },
    { version: 1, decode: decodeRescore },
  );
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [items, setItems] = useState<readonly WspRescoreVerdict[]>([]);
  const [job, setJob] = useState<WspRescoreJob | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const offered = offersRescore(run);

  const load = useCallback((): void => {
    if (candidateId === null || !offered) return;
    void fetchWspRescores(candidateId).then((result) => {
      // A malformed answer lists nothing rather than breaking the run page.
      if (!result.ok) return;
      setItems(Array.isArray(result.value.items) ? result.value.items : []);
      // After a reload, pick up the newest job still queued or running.
      const jobs = Array.isArray(result.value.jobs) ? result.value.jobs : [];
      const live = jobs.find((j) => IN_FLIGHT.has(j.state));
      if (live !== undefined) setJob((current) => current ?? live);
    });
  }, [candidateId, offered]);
  useEffect(load, [load]);

  // Poll the job while it is queued or running; list the new verdict once it is done.
  const jobId = job?.job_id ?? null;
  const inFlight = job !== null && IN_FLIGHT.has(job.state);
  useEffect(() => {
    if (jobId === null || !inFlight) return undefined;
    let stopped = false;
    const timer = setTimeout(() => {
      void fetchWspRescoreJob(jobId).then((result) => {
        if (stopped) return;
        if (!result.ok) {
          setFailure(result.failure);
          return;
        }
        setJob(result.value);
        if (result.value.state === 'done') load();
      });
    }, RESCORE_POLL_MS);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [jobId, inFlight, job, load]);

  if (!offered || candidateId === null) return null;
  const settings = rescoreSettings(draft.value);
  const edit = (patch: Partial<RescoreDraft>): void => draft.set({ ...draft.value, ...patch });
  const rescore = (): void => {
    if (settings === null) return;
    setBusy(true);
    void rescoreWspCandidate(candidateId, settings).then((result) => {
      setBusy(false);
      if (!result.ok) {
        setFailure(result.failure);
        return;
      }
      setFailure(null);
      // 202: a queued job to follow; 200: these settings were scored before (listed below).
      if (isWspRescoreJob(result.value)) setJob(result.value);
      else load();
    });
  };
  const cancel = (): void => {
    if (job === null) return;
    setCancelling(true);
    void cancelWspRescoreJob(job.job_id).then((result) => {
      setCancelling(false);
      if (!result.ok) {
        setFailure(result.failure);
        return;
      }
      setFailure(null);
      setJob(result.value);
    });
  };
  return (
    <div className="mt-3" data-testid="wsp-rescore">
      <div className="text-hint text-dim">
        Re-score the candidate and its controls with new evaluation settings (no editor). A field
        left empty keeps the run&apos;s value. Each re-score is a held-out use. It runs on
        miForge&apos;s worker; its progress shows here.
      </div>
      <div className="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-3">
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Primary sets (names, comma-separated)</span>
          <Input
            entry="id-fallback"
            entryReason="the bundle's held-out set names are listed in the verdict above"
            value={draft.value.primarySets}
            onChange={(event) => edit({ primarySets: event.target.value })}
            data-testid="wsp-rescore-primary"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Minimum gain (points, 0 to 50)</span>
          <Input
            entry="number"
            inputMode="decimal"
            value={draft.value.minGain}
            onChange={(event) => edit({ minGain: event.target.value })}
            data-testid="wsp-rescore-min-gain"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Bootstrap resamples B (100 to 100000)</span>
          <Input
            entry="number"
            inputMode="numeric"
            value={draft.value.b}
            onChange={(event) => edit({ b: event.target.value })}
            data-testid="wsp-rescore-b"
          />
        </label>
      </div>
      <Button
        className="mt-2"
        disabled={busy || settings === null || inFlight}
        onClick={rescore}
        title="Queue a re-score of the candidate, parent and controls with these settings, as a new verdict."
        data-testid="wsp-rescore-action"
      >
        {busy ? 'Queuing…' : inFlight ? 'Re-scoring…' : 'Re-score'}
      </Button>
      {job === null ? null : (
        <div
          className={`mt-2 text-hint ${job.state === 'failed' ? 'text-red' : ''}`}
          role={job.state === 'failed' ? 'alert' : 'status'}
          data-testid="wsp-rescore-job"
          data-state={job.state}
        >
          {rescoreJobText(job)} · <MonoId value={job.job_id} />
          {inFlight ? (
            <Button
              className="ml-2"
              disabled={cancelling}
              onClick={cancel}
              title="Cancel this re-score: it stops at its next control or scorer call and stores no verdict."
              data-testid="wsp-rescore-cancel"
            >
              {cancelling ? 'Cancelling…' : 'Cancel'}
            </Button>
          ) : null}
        </div>
      )}
      {failure === null ? null : (
        <FailureNotice failure={failure} surface="the re-score" className="mt-2" />
      )}
      {items.length === 0 ? null : (
        <ul className="mt-2 text-hint" data-testid="wsp-rescore-list">
          {items.map((item) => (
            <li key={item.verdict_id} data-testid="wsp-rescore-item">
              <span className="font-semibold">{item.value}</span> ·{' '}
              <MonoId value={item.verdict_id} /> · {JSON.stringify(item.rescore?.settings ?? {})}
              {item.per_set
                .filter((set) => set.groups !== undefined)
                .map((set) => (
                  <span key={set.name}>
                    {' '}
                    · {set.name}: {set.value}, {set.groups?.count} {set.groups?.key} groups
                  </span>
                ))}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
