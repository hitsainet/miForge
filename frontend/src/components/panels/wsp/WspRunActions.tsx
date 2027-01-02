/**
 * The WSP run page's actions (ENH-014 PW4; FR-PW4-19 to 24). Each is the twin of an MCP tool:
 *
 * - **Cancel run** (`forge_wsp_cancel_run`): a queued or running run;
 * - **Replay** (`forge_wsp_replay_run`): a completed session or program run with a transcript;
 * - **Rerun program** (`forge_wsp_rerun_program`): a program run's stored program, on a support set;
 * - **Start from this run**: opens WSP runs' start form prefilled from this run's frozen request;
 * - **Verify patch** and **Stack lineage** (`forge_wsp_patch`): the candidate's stored patch files
 *   are fetched here and sent on to the check; their bytes are never rendered;
 * - **Inspect weights** (`forge_wsp_inspect_weights`): the bundle's tensor report, with the digest
 *   it was served with.
 *
 * Each is offered only where the backend can do it, and every refusal renders through
 * `FailureNotice` with its code. The operator's click files no approval (all four tools are
 * class 4, PW4-D5).
 */
import { useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { FailureNotice } from '@/components/common/FailureNotice';
import { MonoId } from '@/components/common/MonoId';
import { Input, Select } from '@/components/common/Field';
import { useNavigation } from '@/contexts/NavigationContext';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';
import type { ApiFailure } from '@/api/errors';
import {
  WSP_MAX_STACK,
  WSP_SUPPORT_KINDS,
  cancelWspRun,
  fetchCandidateLineage,
  inspectWspBundle,
  replayWspRun,
  rerunWspProgram,
  stackCandidateLineage,
  verifyCandidatePatch,
  type WspInspectReport,
  type WspRunDocument,
  type WspStackAnswer,
  type WspSupportKind,
  type WspVerifyAnswer,
} from '@/api/wsp';

const CANCELLABLE = new Set(['queued', 'running']);
const REPLAYABLE_MODES = new Set(['session', 'program']);

const mode = (run: WspRunDocument): string =>
  typeof run.request['mode'] === 'string' ? run.request['mode'] : '';

export const offersWspCancel = (run: WspRunDocument): boolean => CANCELLABLE.has(run.status);

export const offersReplay = (run: WspRunDocument): boolean =>
  run.status === 'completed' && REPLAYABLE_MODES.has(mode(run)) && run.transcript_sha256 !== null;

export const offersRerun = (run: WspRunDocument): boolean =>
  mode(run) === 'program' && typeof run.program_sha256 === 'string';

/** A candidate's own patch verifies alone only when its parent is the bundle (one patch). */
export const offersVerify = (run: WspRunDocument): boolean =>
  run.candidate_id !== null && run.lineage.chain.length === 1;

export const offersStack = (run: WspRunDocument): boolean =>
  run.candidate_id !== null &&
  run.lineage.chain.length > 1 &&
  run.lineage.chain.length <= WSP_MAX_STACK;

function useAct<T>(): {
  busy: boolean;
  failure: ApiFailure | null;
  value: T | null;
  run: (call: () => Promise<{ ok: true; value: T } | { ok: false; failure: ApiFailure }>) => void;
} {
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [value, setValue] = useState<T | null>(null);
  const run = (
    call: () => Promise<{ ok: true; value: T } | { ok: false; failure: ApiFailure }>,
  ): void => {
    setBusy(true);
    void call().then((result) => {
      setBusy(false);
      if (result.ok) {
        setFailure(null);
        setValue(result.value);
      } else {
        setFailure(result.failure);
        setValue(null);
      }
    });
  };
  return { busy, failure, value, run };
}

/** The page head's run actions: Cancel run, Replay, Rerun program, Start from this run. */
export function WspRunHeadActions({
  run,
  onChanged,
}: {
  readonly run: WspRunDocument;
  readonly onChanged: () => void;
}): ReactNode {
  const navigation = useNavigation();
  const cancel = useAct<unknown>();
  const replay = useAct<{ readonly run_id: string }>();
  const rerun = useAct<{ readonly run_id: string }>();
  const [support, setSupport] = useState<WspSupportKind>('practice_train');

  const open = (runId: string): void => navigation.go('wsp-run', { runId });

  return (
    <div className="flex flex-col items-end gap-2" data-testid="wsp-run-actions">
      <div className="flex flex-wrap items-center justify-end gap-2">
        {offersWspCancel(run) ? (
          <Button
            className="text-red"
            disabled={cancel.busy}
            onClick={() =>
              cancel.run(async () => {
                const result = await cancelWspRun(run.run_id);
                if (result.ok) onChanged();
                return result;
              })
            }
            title="Cancel this run now. A running run's worker result is discarded unread."
            data-testid="wsp-cancel-action"
          >
            {cancel.busy ? 'Cancelling…' : 'Cancel run'}
          </Button>
        ) : null}
        {offersReplay(run) ? (
          <Button
            disabled={replay.busy}
            onClick={() =>
              replay.run(async () => {
                const result = await replayWspRun(run.run_id);
                if (result.ok) open(result.value.run_id);
                return result;
              })
            }
            title="Re-run the recorded tool calls in a worker: no editor model, no cost, no approval."
            data-testid="wsp-replay-action"
          >
            {replay.busy ? 'Queuing the replay…' : 'Replay'}
          </Button>
        ) : null}
        {offersRerun(run) ? (
          <span className="flex items-center gap-1">
            <Select
              aria-label="Support set for the rerun"
              closedEnum="wsp.runs.SUPPORT_KINDS: practice, practice_train"
              placeholder="Support set"
              options={WSP_SUPPORT_KINDS.map((kind) => ({ value: kind, label: kind }))}
              value={support}
              onChange={(event) => setSupport(event.target.value as WspSupportKind)}
              data-testid="wsp-rerun-support"
            />
            <Button
              disabled={rerun.busy}
              onClick={() =>
                rerun.run(async () => {
                  const result = await rerunWspProgram(String(run.program_sha256), support);
                  if (result.ok) open(result.value.run_id);
                  return result;
                })
              }
              title="Rebuild this run's stored program on the chosen support set: no editor model."
              data-testid="wsp-rerun-action"
            >
              {rerun.busy ? 'Queuing the rerun…' : 'Rerun program'}
            </Button>
          </span>
        ) : null}
        <Button
          onClick={() => navigation.go('wsp-runs', { from: run.run_id })}
          title="Open the start form with this run's frozen request filled in"
          data-testid="wsp-start-from-action"
        >
          Start from this run
        </Button>
      </div>
      {[cancel, replay, rerun].map((act, index) =>
        act.failure === null ? null : (
          <FailureNotice
            key={index}
            failure={act.failure}
            surface={['the cancel', 'the replay', 'the program rerun'][index]!}
            data-testid="wsp-run-action-failure"
          />
        ),
      )}
    </div>
  );
}

/** The candidate's checks: Verify patch (one patch) or Stack lineage (a chain). */
export function WspCandidateChecks({ run }: { readonly run: WspRunDocument }): ReactNode {
  const verify = useAct<WspVerifyAnswer>();
  const stack = useAct<WspStackAnswer>();
  if (run.candidate_id === null) return null;
  const candidateId = run.candidate_id;
  return (
    <div className="mt-3" data-testid="wsp-candidate-checks">
      <div className="flex flex-wrap gap-2">
        {offersVerify(run) ? (
          <Button
            disabled={verify.busy}
            onClick={() =>
              verify.run(() => verifyCandidatePatch(candidateId, run.lineage.bundle_sha256))
            }
            title="Apply the stored patch to the bundle's tensors and report what it rebuilds. Writes nothing."
            data-testid="wsp-verify-action"
          >
            {verify.busy ? 'Verifying…' : 'Verify patch'}
          </Button>
        ) : null}
        {offersStack(run) ? (
          <Button
            disabled={stack.busy}
            onClick={() =>
              stack.run(async () => {
                const lineage = await fetchCandidateLineage(candidateId);
                if (!lineage.ok) return lineage;
                return stackCandidateLineage(lineage.value);
              })
            }
            title="Compose the lineage's patches, bundle first, into one and report its digests. Writes nothing."
            data-testid="wsp-stack-action"
          >
            {stack.busy ? 'Stacking…' : 'Stack lineage'}
          </Button>
        ) : null}
      </div>
      {verify.failure === null ? null : (
        <FailureNotice failure={verify.failure} surface="the patch check" className="mt-2" />
      )}
      {stack.failure === null ? null : (
        <FailureNotice failure={stack.failure} surface="the lineage stack" className="mt-2" />
      )}
      {verify.value === null ? null : (
        <div className="mt-2 text-hint" data-testid="wsp-verify-result">
          <div>{verify.value.verified ? 'Verified' : 'Not verified'}</div>
          <div>
            Patch <MonoId value={verify.value.patch_sha256} /> · content{' '}
            <MonoId value={verify.value.content_sha256} /> · {verify.value.changed_entries_total}{' '}
            changed entries
          </div>
          <ul>
            {verify.value.tensors.map((tensor) => (
              <li key={tensor.name}>
                {tensor.name}: <MonoId value={tensor.edited_sha256} />
              </li>
            ))}
          </ul>
        </div>
      )}
      {stack.value === null ? null : (
        <div className="mt-2 text-hint" data-testid="wsp-stack-result">
          {stack.value.no_change ? (
            'The lineage changes nothing: no_change.'
          ) : (
            <>
              Stacked patch <MonoId value={stack.value.patch_sha256 ?? '—'} /> · content{' '}
              <MonoId value={stack.value.content_sha256 ?? '—'} />
            </>
          )}
        </div>
      )}
    </div>
  );
}

/** Tensor names typed as a comma- or space-separated list, without blanks or repeats. */
export function cosineNames(text: string): readonly string[] {
  return [...new Set(text.split(/[\s,]+/).filter((name) => name.length > 0))];
}

/**
 * Inspect weights: the bundle's tensor report, shown as data, with its served digest. The
 * optional cosine names are the route's `cosine_with`, which `forge_wsp_inspect_weights` takes
 * too (train PW4 review: the screen could not send it).
 */
export function WspInspectWeights({ bundleSha256 }: { readonly bundleSha256: string }): ReactNode {
  const inspect = useAct<WspInspectReport>();
  // Kept in this browser like every other entry on a screen (task 13.0's rule).
  const cosineDraft = usePersistentState<string>(DRAFT_KEYS.wspInspectCosine(bundleSha256), '', {
    version: 1,
    decode: (data) => (typeof data === 'string' ? data : null),
  });
  const cosine = cosineDraft.value;
  const setCosine = cosineDraft.set;
  return (
    <div className="mt-2" data-testid="wsp-inspect">
      <label className="block text-hint">
        Compare by cosine (tensor names, optional)
        <Input
          entry="id-fallback"
          entryReason="the bundle's tensor names are listed in the inspect report itself"
          value={cosine}
          onChange={(event) => setCosine(event.target.value)}
          data-testid="wsp-inspect-cosine"
        />
      </label>
      <Button
        disabled={inspect.busy}
        onClick={() => inspect.run(() => inspectWspBundle(bundleSha256, cosineNames(cosine)))}
        title="Per-tensor statistics of this bundle, computed with no model. Writes nothing."
        data-testid="wsp-inspect-action"
      >
        {inspect.busy ? 'Inspecting…' : 'Inspect weights'}
      </Button>
      {inspect.failure === null ? null : (
        <FailureNotice failure={inspect.failure} surface="the weight inspection" className="mt-2" />
      )}
      {inspect.value === null ? null : (
        <div className="mt-2 text-hint" data-testid="wsp-inspect-result">
          <div>
            Served as <MonoId value={inspect.value.servedSha256 ?? '—'} />
          </div>
          <pre className="mt-1 max-h-96 overflow-auto whitespace-pre-wrap wrap-break-word">
            {JSON.stringify(inspect.value.report, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}
