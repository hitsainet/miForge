/**
 * Submit a program like this run, and Re-score (2026-12-26), through the mounted `WspRunPage` with
 * `fetch` stubbed under the real `api/client.ts`: removing either component's JSX use, its call or
 * its body turns a test here red. Each asserts the method, path, body and count of the requests.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import type { WspProgress, WspRunDocument } from '@/api/wsp';
import { WSP_RUN_DOCUMENT, WSP_RUN_ID, WSP_RUN_PROGRESS } from '@/testing/stubBackend';
import { WspRunPage } from './WspRunPage';
import { RESCORE_POLL_MS, rescoreJobText, rescoreSettings } from './WspSubmitRescore';

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });
const CANDIDATE = 'wspc_0123456789ab';

interface Sent {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
}

let sent: Sent[];
let originalFetch: typeof globalThis.fetch;

const json = (value: unknown, status = 200): Response =>
  new Response(JSON.stringify(value), { status, headers: { 'content-type': 'application/json' } });

const RESCORE = {
  verdict_id: 'wspv_rescore0001',
  value: 'not_significant',
  request_sha256: 'c'.repeat(64),
  evaluated_at: '2026-12-26T00:00:00Z',
  reasons: [],
  rescore: { of_request_sha256: 'a'.repeat(64), settings: { B: 300 } },
  per_set: [{ name: 'eval', value: 'not_significant', groups: { key: 'source', count: 3 } }],
};

const JOB = {
  job_id: 'wsprj_0123456789abcdef',
  candidate_id: CANDIDATE,
  state: 'queued',
  phase: 'queued for the worker',
  progress: null,
  settings: { B: 300 },
  request_sha256: 'c'.repeat(64),
  of_request_sha256: 'a'.repeat(64),
  task_id: 't',
  verdict_id: null,
  verdict_value: null,
  error_code: null,
  error_message: null,
  created_at: '2026-12-26T00:00:00Z',
  started_at: null,
  finished_at: null,
  updated_at: '2026-12-26T00:00:00Z',
  next_steps: [],
  queued: true,
  deduplicated: false,
};

/** What `GET /wsp/rescore-jobs/{id}` answers, one per read (the last repeats). */
let jobReads: Record<string, unknown>[];
/** The jobs `GET …/rescores` lists before any POST (a job in flight after a reload). */
let listedJobs: Record<string, unknown>[];
/** What `POST …/rescore` answers: the queued job (202) or a stored verdict (200). */
let postAnswer: Record<string, unknown>;

beforeEach(() => {
  sent = [];
  jobReads = [];
  listedJobs = [];
  postAnswer = JOB;
  originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    sent.push({
      method,
      path: url.pathname,
      body: init?.body === undefined ? undefined : JSON.parse(String(init.body)),
    });
    if (url.pathname.endsWith('/reverdicts')) return json({ items: [], count: 0 });
    if (url.pathname.endsWith('/cancel')) {
      return json({
        ...JOB,
        state: 'failed',
        phase: 'failed',
        error_code: 'wsp_rescore_cancelled',
        error_message: 'Cancelled by the operator.',
      });
    }
    if (url.pathname.includes('/rescore-jobs/')) {
      const next = jobReads.length > 1 ? jobReads.shift() : jobReads[0];
      return json(next);
    }
    if (url.pathname.endsWith('/rescores')) {
      const made =
        sent.some((s) => s.method === 'POST' && s.path.endsWith('/rescore')) ||
        listedJobs.length > 0;
      const done = jobReads.length > 0 ? jobReads[jobReads.length - 1]?.state === 'done' : true;
      const scored = made && done;
      return json({ items: scored ? [RESCORE] : [], count: scored ? 1 : 0, jobs: listedJobs });
    }
    if (url.pathname.endsWith('/rescore'))
      return json(postAnswer, 'job_id' in postAnswer ? 202 : 200);
    return json({
      run_id: 'wsp_new000000001',
      request_sha256: 'd'.repeat(64),
      status: 'queued',
      program_sha256: 'e'.repeat(64),
      author: { kind: 'person', name: 'operator' },
    });
  }) as typeof fetch;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function mount(change: Partial<WspRunDocument> & { request?: Record<string, unknown> }) {
  const run = {
    ...(WSP_RUN_DOCUMENT as unknown as WspRunDocument),
    request: { kind: 'repair', mode: 'session', task: 't' },
    ...change,
  } as WspRunDocument;
  render(
    <NavigationProvider initialScreen="wsp-run" initialParams={{ runId: WSP_RUN_ID }}>
      <WspRunPage
        fetchRun={() => ok(run)}
        fetchProgress={() => ok(WSP_RUN_PROGRESS as unknown as WspProgress)}
        fetchCalls={() => ok({ run_id: WSP_RUN_ID, calls: [], next_after_seq: null } as never)}
        fetchTranscript={() =>
          ok({ run_id: WSP_RUN_ID, transcript_sha256: null, entries: [], partial: false })
        }
      />
    </NavigationProvider>,
  );
}

const posts = (): Sent[] => sent.filter((s) => s.method === 'POST');

describe('Submit a program like this run', () => {
  it('sends one POST with the run, the program and the support set', async () => {
    mount({ status: 'completed' });
    const source = await screen.findByTestId('wsp-submit-program-source');
    fireEvent.change(source, { target: { value: 'def edit(base, support):\n    return {}\n' } });
    fireEvent.click(screen.getByTestId('wsp-submit-program-action'));
    await waitFor(() => expect(posts()).toHaveLength(1));
    expect(posts()[0]).toEqual({
      method: 'POST',
      path: '/api/v1/wsp/submissions',
      body: {
        like_run_id: WSP_RUN_ID,
        program: 'def edit(base, support):\n    return {}\n',
        support_set: { kind: 'practice_train' },
      },
    });
  });

  it('is not offered on an inspect run or a rerun', async () => {
    mount({ request: { kind: 'inspect', mode: 'session' } });
    await screen.findByTestId('wsp-run-actions');
    expect(screen.queryByTestId('wsp-submit-program')).toBeNull();
  });

  it('shows who wrote a submitted program', async () => {
    mount({
      request: {
        kind: 'repair',
        mode: 'program_rerun',
        author: { kind: 'agent', name: 'agent:forge-mcp' },
      },
    });
    expect((await screen.findByTestId('wsp-run-author')).textContent).toContain(
      'agent:forge-mcp (agent)',
    );
    expect(screen.queryByTestId('wsp-submit-program')).toBeNull();
  });
});

describe('Re-score', () => {
  const verdict = { ...RESCORE, rescore: undefined, value: 'improved' };

  it('sends only the settings filled in, then lists the stored re-score (200)', async () => {
    postAnswer = RESCORE;
    mount({ candidate_id: CANDIDATE, verdict: verdict as never });
    fireEvent.change(await screen.findByTestId('wsp-rescore-b'), { target: { value: '300' } });
    fireEvent.click(screen.getByTestId('wsp-rescore-action'));
    await waitFor(() => expect(screen.getByTestId('wsp-rescore-list')).toBeTruthy());
    expect(posts()).toEqual([
      { method: 'POST', path: `/api/v1/wsp/candidates/${CANDIDATE}/rescore`, body: { B: 300 } },
    ]);
    expect(screen.getByTestId('wsp-rescore-item').textContent).toContain('3 source groups');
    expect(screen.queryByTestId('wsp-rescore-job')).toBeNull();
  });

  describe('a queued job', () => {
    beforeEach(() => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
    });
    afterEach(() => {
      vi.useRealTimers();
    });

    const jobGets = (): Sent[] =>
      sent.filter((s) => s.method === 'GET' && s.path === `/api/v1/wsp/rescore-jobs/${JOB.job_id}`);

    it('shows queued, then running with its progress, then done, polling the job', async () => {
      jobReads = [
        {
          ...JOB,
          state: 'running',
          phase: 'scoring on the held-out sets',
          progress: { done: 1, total: 3 },
        },
        {
          ...JOB,
          state: 'done',
          phase: 'done',
          verdict_id: 'wspv_rescore0001',
          verdict_value: 'not_significant',
          progress: { done: 3, total: 3 },
        },
      ];
      mount({ candidate_id: CANDIDATE, verdict: verdict as never });
      fireEvent.change(await screen.findByTestId('wsp-rescore-b'), { target: { value: '300' } });
      fireEvent.click(screen.getByTestId('wsp-rescore-action'));
      const line = await screen.findByTestId('wsp-rescore-job');
      expect(line.getAttribute('data-state')).toBe('queued');
      expect(line.textContent).toContain('Queued: queued for the worker');
      expect((screen.getByTestId('wsp-rescore-action') as HTMLButtonElement).disabled).toBe(true);
      expect(jobGets()).toHaveLength(0);
      await vi.advanceTimersByTimeAsync(RESCORE_POLL_MS);
      await waitFor(() =>
        expect(screen.getByTestId('wsp-rescore-job').getAttribute('data-state')).toBe('running'),
      );
      expect(screen.getByTestId('wsp-rescore-job').textContent).toContain(
        'Running: scoring on the held-out sets (1 of 3)',
      );
      await vi.advanceTimersByTimeAsync(RESCORE_POLL_MS);
      await waitFor(() =>
        expect(screen.getByTestId('wsp-rescore-job').getAttribute('data-state')).toBe('done'),
      );
      expect(screen.getByTestId('wsp-rescore-job').textContent).toContain(
        'Done: verdict not_significant (wspv_rescore0001)',
      );
      await waitFor(() => expect(screen.getByTestId('wsp-rescore-list')).toBeTruthy());
      expect(jobGets()).toHaveLength(2);
      expect(posts()).toHaveLength(1);
      // Done: no more reads.
      await vi.advanceTimersByTimeAsync(RESCORE_POLL_MS * 3);
      expect(jobGets()).toHaveLength(2);
      expect((screen.getByTestId('wsp-rescore-action') as HTMLButtonElement).disabled).toBe(false);
    });

    it('shows a failure plainly, with its code and message', async () => {
      jobReads = [
        {
          ...JOB,
          state: 'failed',
          phase: 'failed',
          error_code: 'wsp_scorer_busy',
          error_message: 'the scorer is busy',
        },
      ];
      mount({ candidate_id: CANDIDATE, verdict: verdict as never });
      fireEvent.change(await screen.findByTestId('wsp-rescore-b'), { target: { value: '300' } });
      fireEvent.click(screen.getByTestId('wsp-rescore-action'));
      await screen.findByTestId('wsp-rescore-job');
      await vi.advanceTimersByTimeAsync(RESCORE_POLL_MS);
      await waitFor(() =>
        expect(screen.getByTestId('wsp-rescore-job').getAttribute('data-state')).toBe('failed'),
      );
      const line = screen.getByTestId('wsp-rescore-job');
      expect(line.getAttribute('role')).toBe('alert');
      expect(line.textContent).toContain('Failed: wsp_scorer_busy: the scorer is busy');
      expect(screen.queryByTestId('wsp-rescore-list')).toBeNull();
    });

    it('cancels a running job with one POST, then stops polling and offers no cancel', async () => {
      const running = {
        ...JOB,
        state: 'running',
        phase: 'building selection-matched controls (cuda)',
        progress: { done: 7, total: 60 },
        measure_device: { kind: 'cuda', gpu_uuid: 'GPU-x', name: 'RTX Test' },
      };
      listedJobs = [running];
      jobReads = [running];
      mount({ candidate_id: CANDIDATE, verdict: verdict as never });
      const line = await screen.findByTestId('wsp-rescore-job');
      expect(line.textContent).toContain(
        'Running: building selection-matched controls (cuda) (7 of 60) [on RTX Test]',
      );
      fireEvent.click(screen.getByTestId('wsp-rescore-cancel'));
      await waitFor(() =>
        expect(screen.getByTestId('wsp-rescore-job').getAttribute('data-state')).toBe('failed'),
      );
      expect(posts()).toEqual([
        {
          method: 'POST',
          path: `/api/v1/wsp/rescore-jobs/${JOB.job_id}/cancel`,
          body: undefined,
        },
      ]);
      expect(screen.getByTestId('wsp-rescore-job').textContent).toContain(
        'Failed: wsp_rescore_cancelled',
      );
      expect(screen.queryByTestId('wsp-rescore-cancel')).toBeNull();
      const reads = jobGets().length;
      await vi.advanceTimersByTimeAsync(RESCORE_POLL_MS * 3);
      expect(jobGets()).toHaveLength(reads);
    });

    it('picks up a job still in flight after a reload', async () => {
      listedJobs = [{ ...JOB, state: 'running', phase: 'rebuilding the heads' }];
      jobReads = [{ ...JOB, state: 'running', phase: 'rebuilding the heads' }];
      mount({ candidate_id: CANDIDATE, verdict: verdict as never });
      const line = await screen.findByTestId('wsp-rescore-job');
      expect(line.textContent).toContain('Running: rebuilding the heads');
      await vi.advanceTimersByTimeAsync(RESCORE_POLL_MS);
      await waitFor(() => expect(jobGets()).toHaveLength(1));
      expect(posts()).toHaveLength(0);
    });
  });

  it('words each state', () => {
    const base = JOB as never as Parameters<typeof rescoreJobText>[0];
    expect(rescoreJobText({ ...base, state: 'running', progress: { done: 2, total: 5 } })).toBe(
      'Running: queued for the worker (2 of 5)',
    );
    expect(rescoreJobText({ ...base, state: 'failed', error_code: 'x', error_message: 'y' })).toBe(
      'Failed: x: y',
    );
  });

  it('is not offered before a verdict, and sends nothing with no setting', async () => {
    mount({ candidate_id: CANDIDATE, verdict: null });
    await screen.findByTestId('wsp-run-actions');
    expect(screen.queryByTestId('wsp-rescore')).toBeNull();
    expect(rescoreSettings({ primarySets: ' ', minGain: '', b: '' })).toBeNull();
    expect(rescoreSettings({ primarySets: 'eval, eval nonsense', minGain: '2', b: '' })).toEqual({
      primary_sets: ['eval', 'nonsense'],
      min_gain_pp: 2,
    });
  });
});
