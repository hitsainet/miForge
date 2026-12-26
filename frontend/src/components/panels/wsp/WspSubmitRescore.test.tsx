/**
 * Submit a program like this run, and Re-score (2026-12-26), through the mounted `WspRunPage` with
 * `fetch` stubbed under the real `api/client.ts`: removing either component's JSX use, its call or
 * its body turns a test here red. Each asserts the method, path, body and count of the requests.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import type { WspProgress, WspRunDocument } from '@/api/wsp';
import { WSP_RUN_DOCUMENT, WSP_RUN_ID, WSP_RUN_PROGRESS } from '@/testing/stubBackend';
import { WspRunPage } from './WspRunPage';
import { rescoreSettings } from './WspSubmitRescore';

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

beforeEach(() => {
  sent = [];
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
    if (url.pathname.endsWith('/rescores')) {
      const made = sent.some((s) => s.method === 'POST' && s.path.endsWith('/rescore'));
      return json({ items: made ? [RESCORE] : [], count: made ? 1 : 0 });
    }
    if (url.pathname.endsWith('/rescore')) return json(RESCORE);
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

  it('sends only the settings filled in, then lists the re-score', async () => {
    mount({ candidate_id: CANDIDATE, verdict: verdict as never });
    fireEvent.change(await screen.findByTestId('wsp-rescore-b'), { target: { value: '300' } });
    fireEvent.click(screen.getByTestId('wsp-rescore-action'));
    await waitFor(() => expect(screen.getByTestId('wsp-rescore-list')).toBeTruthy());
    expect(posts()).toEqual([
      { method: 'POST', path: `/api/v1/wsp/candidates/${CANDIDATE}/rescore`, body: { B: 300 } },
    ]);
    expect(screen.getByTestId('wsp-rescore-item').textContent).toContain('3 source groups');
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
