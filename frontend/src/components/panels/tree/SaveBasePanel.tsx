/**
 * "Save a base as a checkpoint" (024 11.2, option A). A plain Hugging Face directory or a Hub
 * repository becomes `import-<name>-<digest>/step-000000`, a root checkpoint that records where
 * it came from and the source's weights digest. It is a COPY (about the size of the weights),
 * so the checkpoint stays valid when the source changes. An adapter trained from it can merge.
 *
 * The panel FOLLOWS the save to its outcome (2026-12-25): it polls
 * `GET /checkpoints/save-base/{job_id}` until the save succeeded or failed and says which, with
 * the reason. Before, it said "Queued" forever, even after the worker had refused the save. While
 * a save is in flight the button is disabled, so a second click cannot queue a second save (the
 * server also returns the save already in flight for the same source).
 *
 * The directory is a PICKER over `GET /models/local` (the list `forge_list_local_models` reads),
 * with typed entry kept for a directory the bounded walk does not reach (debt 2026-12-26 item 5).
 */
import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { Input } from '../../common/Field';
import { Picker, type PickerOption } from '@/components/common/Picker';
import { fetchLocalModels, type LocalModelListing } from '@/api/modelsLocal';
import { useListing } from '@/hooks/useListing';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import {
  fetchSaveBaseJob,
  fetchSaveBaseJobs,
  saveBaseCheckpoint,
  type SaveBaseJob,
} from '@/api/checkpoints';
import { describeFailure } from '@/api/errors';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS, asRecord } from '@/stores/draftStorage';

interface SaveBaseDraft {
  readonly path: string;
  readonly repo: string;
  readonly revision: string;
}

const EMPTY: SaveBaseDraft = { path: '', repo: '', revision: '' };

function decodeDraft(data: unknown): SaveBaseDraft | null {
  const record = asRecord(data);
  if (record === null) return null;
  const text = (key: string) => (typeof record[key] === 'string' ? (record[key] as string) : '');
  return { path: text('path'), repo: text('repo'), revision: text('revision') };
}

/** How often an in-flight save is read. A save of an 8B model takes minutes. */
export const SAVE_BASE_POLL_MS = 3000;

const IN_FLIGHT: readonly SaveBaseJob['status'][] = ['queued', 'running'];

function describeJob(job: SaveBaseJob): string {
  switch (job.status) {
    case 'queued':
      return `Queued (${job.job_id}). Waiting for the worker.`;
    case 'running':
      return `Saving ${job.source} (${job.job_id}): copying the weights.`;
    case 'succeeded':
      return job.already_saved
        ? `Already saved as ${job.checkpoint ?? 'a checkpoint'}; nothing new was written.`
        : `Saved as ${job.checkpoint ?? 'a checkpoint'}.`;
    case 'failed':
      return `The save failed: ${job.error_code ?? 'error'}: ${job.error_message ?? 'no reason was recorded'}`;
  }
}

/** Plain model directories with weights: a miForge checkpoint is already a checkpoint. */
export function baseDirectoryOptions(listing: LocalModelListing): readonly PickerOption[] {
  return listing.models
    .filter((row) => row.has_weights && row.kind !== 'checkpoint')
    .map((row) => ({
      value: row.path,
      label: row.relative_path,
      detail: `${row.architecture ?? 'architecture not read'} · under ${row.root}`,
      keywords: row.path,
    }));
}

const loadBaseDirectories = (): ReturnType<typeof fetchLocalModels> =>
  fetchLocalModels({ hasWeights: true, limit: 500 });

export function SaveBasePanel({
  onSaved,
  loadModels = loadBaseDirectories,
}: {
  readonly onSaved?: () => void;
  readonly loadModels?: () => ReturnType<typeof fetchLocalModels>;
}) {
  const directories = useListing(loadModels, baseDirectoryOptions);
  const pathId = useId();
  // Kept in this browser like every other entry on a screen (task 13.0's rule).
  const draft = usePersistentState<SaveBaseDraft>(DRAFT_KEYS.saveBase, EMPTY, {
    version: 1,
    decode: decodeDraft,
  });
  const { path, repo, revision } = draft.value;
  const setPath = (value: string) => draft.set({ ...draft.value, path: value });
  const setRepo = (value: string) => draft.set({ ...draft.value, repo: value });
  const setRevision = (value: string) => draft.set({ ...draft.value, revision: value });
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // The save being followed. Set from a submit, or on mount from the newest save still in flight
  // (a reload must not lose sight of it, nor offer a second click).
  const [jobId, setJobId] = useState<string | null>(null);
  const onSavedRef = useRef(onSaved);
  useEffect(() => {
    onSavedRef.current = onSaved;
  }, [onSaved]);
  const one = (path.trim() === '') !== (repo.trim() === '');

  useEffect(() => {
    let cancelled = false;
    void fetchSaveBaseJobs(1).then((result) => {
      if (cancelled || !result.ok) return;
      // Defensive: an older server answers this path with something else.
      const newest = Array.isArray(result.value?.jobs) ? result.value.jobs[0] : undefined;
      if (newest !== undefined && IN_FLIGHT.includes(newest.status)) {
        setJobId((current) => current ?? newest.job_id);
        setMessage((current) => current ?? describeJob(newest));
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const follow = useCallback(async (id: string): Promise<boolean> => {
    const result = await fetchSaveBaseJob(id);
    if (!result.ok) {
      setMessage(`Could not read the save's status: ${describeFailure(result.failure)}`);
      return true; // keep following: a read failure is not the save's outcome
    }
    setMessage(describeJob(result.value));
    if (IN_FLIGHT.includes(result.value.status)) return true;
    setJobId(null);
    if (result.value.status === 'succeeded') onSavedRef.current?.();
    return false;
  }, []);

  useEffect(() => {
    if (jobId === null) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    // The next read is scheduled after the previous one resolves (useRecordPolling's rule).
    const tick = async (): Promise<void> => {
      const again = await follow(jobId);
      if (cancelled || !again) return;
      timer = setTimeout(() => void tick(), SAVE_BASE_POLL_MS);
    };
    timer = setTimeout(() => void tick(), SAVE_BASE_POLL_MS);
    return () => {
      cancelled = true;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [jobId, follow]);

  const submit = async () => {
    setBusy(true);
    const result = await saveBaseCheckpoint({
      path: path.trim() || undefined,
      repo: repo.trim() || undefined,
      revision: repo.trim() ? revision.trim() || undefined : undefined,
    });
    setBusy(false);
    if (!result.ok) {
      setMessage(describeFailure(result.failure));
      return;
    }
    const answer = result.value;
    if (answer.already_saved || answer.job_id === null) {
      setMessage(`Already saved as ${answer.checkpoint ?? 'a checkpoint'}; nothing was queued.`);
      onSavedRef.current?.();
      return;
    }
    setMessage(
      answer.deduplicated
        ? `This save is already ${answer.save_status} (${answer.job_id}); following it.`
        : `Queued (${answer.job_id}). Waiting for the worker.`,
    );
    setJobId(answer.job_id);
  };

  const inFlight = busy || jobId !== null;

  return (
    <Card>
      <h3 className="text-sm font-semibold">Save a base model as a checkpoint</h3>
      <p className="text-xs">
        Name a model directory or a Hub repository (not both). miForge copies the weights into a new
        root checkpoint and records the source&apos;s digest, so an adapter trained from it can be
        merged. The copy costs about the size of the weights on disk.
      </p>
      <div className="block text-xs">
        <label htmlFor={pathId}>Base directory</label>
        <Picker
          id={pathId}
          value={path}
          onChange={setPath}
          listing={directories.listing}
          placeholder="Choose a model directory"
          empty="No model directory with weights is under the model roots."
          surface="the model directory list"
          freeText={{
            reason: `The list looks ${directories.value?.max_depth ?? 'a limited number of'} levels below each model root; a typed path must still be under a model root.`,
          }}
          data-testid="save-base-path-input"
        />
      </div>
      <label className="block text-xs">
        Hub repository
        <Input
          aria-label="Hub repository"
          data-testid="save-base-repo-input"
          entry="id-fallback"
          entryReason="any Hugging Face Hub repository; the Hub cannot be listed here"
          value={repo}
          onChange={(e) => setRepo(e.target.value)}
        />
      </label>
      <label className="block text-xs">
        Revision
        <Input
          aria-label="Revision"
          data-testid="save-base-revision-input"
          entry="id-fallback"
          entryReason="a commit, branch or tag of the named Hub repository"
          value={revision}
          disabled={repo.trim() === ''}
          onChange={(e) => setRevision(e.target.value)}
        />
      </label>
      <Button disabled={!one || inFlight} onClick={() => void submit()}>
        {jobId !== null ? 'Saving…' : 'Save as checkpoint'}
      </Button>
      {message === null ? null : <p role="status">{message}</p>}
    </Card>
  );
}
