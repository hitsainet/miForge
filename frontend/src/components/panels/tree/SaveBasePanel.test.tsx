import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';

const save = vi.fn();
const job = vi.fn();
const jobs = vi.fn();
vi.mock('@/api/checkpoints', () => ({
  saveBaseCheckpoint: (a: unknown) => save(a),
  fetchSaveBaseJob: (id: string) => job(id),
  fetchSaveBaseJobs: (limit: number) => jobs(limit),
}));
const models = vi.fn();
vi.mock('@/api/modelsLocal', () => ({
  fetchLocalModels: (q: unknown) => models(q),
}));
vi.mock('@/api/errors', () => ({
  describeFailure: (f: { message: string }) => f.message,
}));

import { SAVE_BASE_POLL_MS, SaveBasePanel } from './SaveBasePanel';

const JOB = {
  job_id: 'sbj_1',
  source_kind: 'hub',
  source: 'meta-llama/Llama-3.1-8B-Instruct',
  checkpoint: null,
  already_saved: null,
  error_code: null,
  error_message: null,
};

const queued = (over: Record<string, unknown> = {}) => ({
  ok: true,
  value: {
    job_id: 'sbj_1',
    save_status: 'queued',
    queued: true,
    deduplicated: false,
    already_saved: false,
    ...over,
  },
});

const nameRepo = () => {
  fireEvent.change(screen.getByLabelText('Hub repository'), {
    target: { value: 'meta-llama/Llama-3.1-8B-Instruct' },
  });
};

const row = (over: Record<string, unknown>) => ({
  root: '/data/models',
  kind: 'directory',
  architecture: 'LlamaForCausalLM',
  has_weights: true,
  has_tokenizer: true,
  config_path: '',
  modified_at: '',
  ...over,
});
const LISTING = {
  models: [
    row({ path: '/data/models/llama-8b', relative_path: 'llama-8b' }),
    row({ path: '/data/models/ckpt', relative_path: 'ckpt', kind: 'checkpoint' }),
    row({ path: '/data/models/empty', relative_path: 'empty', has_weights: false }),
  ],
  total: 3,
  limit: 500,
  offset: 0,
  roots: ['/data/models'],
  unreadable_roots: [],
  max_depth: 3,
};

const button = () => screen.getByRole('button');

/** Let the next scheduled read fire and resolve. */
const nextPoll = async () => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(SAVE_BASE_POLL_MS);
  });
};

describe('SaveBasePanel', () => {
  beforeEach(() => {
    save.mockReset();
    job.mockReset();
    jobs.mockReset();
    jobs.mockResolvedValue({ ok: true, value: { jobs: [] } });
    models.mockReset();
    models.mockResolvedValue({ ok: true, value: LISTING });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('sends exactly the directory, once', async () => {
    save.mockResolvedValue(queued());
    job.mockResolvedValue({ ok: true, value: { ...JOB, status: 'queued' } });
    render(<SaveBasePanel />);
    fireEvent.change(screen.getByLabelText('Base directory'), {
      target: { value: '/data/checkpoints/base-1' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save as checkpoint' }));
    await waitFor(() => expect(screen.getByRole('status').textContent).toMatch(/Queued/));
    expect(save).toHaveBeenCalledTimes(1);
    expect(save).toHaveBeenCalledWith({
      path: '/data/checkpoints/base-1',
      repo: undefined,
      revision: undefined,
    });
  });

  it('follows a queued save to its FAILURE and shows the reason (live 2026-12-25)', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    save.mockResolvedValue(queued());
    job
      .mockResolvedValueOnce({ ok: true, value: { ...JOB, status: 'running' } })
      .mockResolvedValue({
        ok: true,
        value: {
          ...JOB,
          status: 'failed',
          error_code: 'model_placement_failed',
          error_message: 'CUDA out of memory',
        },
      });
    const onSaved = vi.fn();
    render(<SaveBasePanel onSaved={onSaved} />);
    nameRepo();
    fireEvent.click(button());
    await waitFor(() => expect(screen.getByRole('status').textContent).toMatch(/Queued/));
    await nextPoll();
    expect(screen.getByRole('status').textContent).toMatch(/copying the weights/);
    await nextPoll();
    expect(screen.getByRole('status').textContent).toBe(
      'The save failed: model_placement_failed: CUDA out of memory',
    );
    expect(job).toHaveBeenCalledTimes(2);
    expect(job).toHaveBeenCalledWith('sbj_1');
    expect(onSaved).not.toHaveBeenCalled();
    // The outcome stops the polling and gives the button back.
    await nextPoll();
    expect(job).toHaveBeenCalledTimes(2);
    expect(button()).not.toBeDisabled();
  });

  it('follows a save to SUCCESS, names the checkpoint and reloads the tree', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    save.mockResolvedValue(queued());
    job.mockResolvedValue({
      ok: true,
      value: { ...JOB, status: 'succeeded', checkpoint: 'import-llama-abc/step-000000' },
    });
    const onSaved = vi.fn();
    render(<SaveBasePanel onSaved={onSaved} />);
    nameRepo();
    fireEvent.click(button());
    // The next read is scheduled when "Queued" renders, not when the save is sent.
    await waitFor(() => expect(screen.getByRole('status').textContent).toMatch(/Queued/));
    await nextPoll();
    expect(save).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('status').textContent).toBe('Saved as import-llama-abc/step-000000.');
    expect(onSaved).toHaveBeenCalledTimes(1);
  });

  it('offers no second click while a save is in flight', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    save.mockResolvedValue(queued());
    job.mockResolvedValue({ ok: true, value: { ...JOB, status: 'running' } });
    render(<SaveBasePanel />);
    nameRepo();
    fireEvent.click(button());
    await waitFor(() => expect(button()).toBeDisabled());
    fireEvent.click(button());
    await nextPoll();
    fireEvent.click(button());
    expect(save).toHaveBeenCalledTimes(1);
    expect(button()).toBeDisabled();
  });

  it('picks up a save still in flight after a reload and keeps the button disabled', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    jobs.mockResolvedValue({ ok: true, value: { jobs: [{ ...JOB, status: 'running' }] } });
    job.mockResolvedValue({ ok: true, value: { ...JOB, status: 'running' } });
    render(<SaveBasePanel />);
    nameRepo();
    await waitFor(() => expect(screen.getByRole('status').textContent).toMatch(/copying/));
    expect(button()).toBeDisabled();
    await nextPoll();
    expect(job).toHaveBeenCalledWith('sbj_1');
  });

  it('says so when the server returns the save already in flight', async () => {
    save.mockResolvedValue(queued({ deduplicated: true, save_status: 'running' }));
    job.mockResolvedValue({ ok: true, value: { ...JOB, status: 'running' } });
    render(<SaveBasePanel />);
    nameRepo();
    fireEvent.click(button());
    await waitFor(() =>
      expect(screen.getByRole('status').textContent).toBe(
        'This save is already running (sbj_1); following it.',
      ),
    );
  });

  it('says so when the source is already saved, and queues nothing to follow', async () => {
    save.mockResolvedValue({
      ok: true,
      value: {
        job_id: null,
        save_status: 'succeeded',
        queued: false,
        deduplicated: false,
        already_saved: true,
        checkpoint: 'import-llama-abc/step-000000',
      },
    });
    render(<SaveBasePanel />);
    nameRepo();
    fireEvent.click(button());
    await waitFor(() =>
      expect(screen.getByRole('status').textContent).toBe(
        'Already saved as import-llama-abc/step-000000; nothing was queued.',
      ),
    );
    expect(job).not.toHaveBeenCalled();
    expect(button()).not.toBeDisabled();
  });

  it('refuses to send with both or neither source named', () => {
    render(<SaveBasePanel />);
    expect(button()).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Base directory'), { target: { value: '/a' } });
    fireEvent.change(screen.getByLabelText('Hub repository'), { target: { value: 'o/r' } });
    expect(button()).toBeDisabled();
  });

  it('renders the server refusal', async () => {
    save.mockResolvedValue({ ok: false, failure: { message: 'save_base_already_a_checkpoint' } });
    render(<SaveBasePanel />);
    fireEvent.change(screen.getByLabelText('Hub repository'), { target: { value: 'o/r' } });
    fireEvent.click(button());
    await waitFor(() =>
      expect(screen.getByRole('status').textContent).toBe('save_base_already_a_checkpoint'),
    );
  });

  it('picks the directory from the local-models list and sends exactly it (debt 2026-12-26 item 5)', async () => {
    save.mockResolvedValue(queued());
    job.mockResolvedValue({ ok: true, value: { ...JOB, status: 'queued' } });
    render(<SaveBasePanel />);
    await waitFor(() => expect(models).toHaveBeenCalledTimes(1));
    expect(models).toHaveBeenCalledWith({ hasWeights: true, limit: 500 });
    fireEvent.click(screen.getByLabelText('Base directory'));
    const options = await screen.findAllByRole('option');
    // A plain directory with weights only: not a checkpoint, not a directory without weights.
    expect(options.map((o) => o.textContent)).toEqual([expect.stringContaining('llama-8b')]);
    fireEvent.mouseDown(options[0]!);
    fireEvent.click(options[0]!);
    fireEvent.click(screen.getByRole('button', { name: 'Save as checkpoint' }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(save).toHaveBeenCalledWith({
      path: '/data/models/llama-8b',
      repo: undefined,
      revision: undefined,
    });
  });
});
