/**
 * The WSP run page's actions (ENH-014 PW4; FR-PW4-19 to 24), through the mounted page: each test
 * renders `WspRunPage` (its reads injected) and stubs `fetch` under the real `api/client.ts`, so
 * removing an action's JSX use, its call or its body turns a test here red. Each asserts the
 * method, path and body of every request the click sends, and none where the action is absent.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import type { WspProgress, WspRunDocument } from '@/api/wsp';
import { WSP_RUN_DOCUMENT, WSP_RUN_ID, WSP_RUN_PROGRESS } from '@/testing/stubBackend';
import { WspRunPage } from './WspRunPage';

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });
const BUNDLE = 'b'.repeat(64);
const PROGRAM = 'e'.repeat(64);

interface Sent {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
}

let sent: Sent[];
let originalFetch: typeof globalThis.fetch;
let answers: Record<string, () => Response>;

const json = (value: unknown, status = 200, headers: Record<string, string> = {}): Response =>
  new Response(JSON.stringify(value), {
    status,
    headers: { 'content-type': 'application/json', ...headers },
  });

beforeEach(() => {
  sent = [];
  answers = {};
  originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    sent.push({
      method,
      path: url.pathname,
      body: init?.body === undefined ? undefined : JSON.parse(String(init.body)),
    });
    const answer = answers[`${method} ${url.pathname}`];
    return answer ? answer() : json({ run_id: 'wsp_new000000001', status: 'queued' });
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

const writes = (): Sent[] => sent.filter((s) => s.method !== 'GET' || s.path.includes('/patch'));

describe('Cancel run (FR-PW4-19)', () => {
  it('sends one POST with no body for a running run', async () => {
    mount({ status: 'running' });
    fireEvent.click(await screen.findByTestId('wsp-cancel-action'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()).toEqual([
      { method: 'POST', path: `/api/v1/wsp/runs/${WSP_RUN_ID}/cancel`, body: undefined },
    ]);
  });

  it('is absent on a completed run, and a refusal shows its code', async () => {
    mount({ status: 'completed' });
    await screen.findByTestId('wsp-run-actions');
    expect(screen.queryByTestId('wsp-cancel-action')).toBeNull();
    expect(writes()).toEqual([]);
  });

  it('shows wsp_run_not_cancellable by name', async () => {
    answers[`POST /api/v1/wsp/runs/${WSP_RUN_ID}/cancel`] = () =>
      json({ error: { code: 'wsp_run_not_cancellable', message: 'done', details: {} } }, 409);
    mount({ status: 'queued' });
    fireEvent.click(await screen.findByTestId('wsp-cancel-action'));
    expect(await screen.findByText(/wsp_run_not_cancellable/)).toBeTruthy();
  });
});

describe('Replay and Rerun program (FR-PW4-20, 21)', () => {
  it('replays a completed session run with a transcript in one POST', async () => {
    mount({ status: 'completed', transcript_sha256: 'c'.repeat(64) });
    fireEvent.click(await screen.findByTestId('wsp-replay-action'));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toEqual({
      method: 'POST',
      path: `/api/v1/wsp/runs/${WSP_RUN_ID}/replay`,
      body: undefined,
    });
  });

  it('offers no replay without a transcript', async () => {
    mount({ status: 'completed', transcript_sha256: null });
    await screen.findByTestId('wsp-run-actions');
    expect(screen.queryByTestId('wsp-replay-action')).toBeNull();
  });

  // Both kinds (train PW4 review, control U20: a call hard-coding `practice` survived the one
  // case that chose `practice`).
  it.each(['practice', 'practice_train'])(
    'reruns a program with exactly {support_set: {kind: %s}}',
    async (kind) => {
      mount({
        status: 'completed',
        program_sha256: PROGRAM,
        request: { kind: 'repair', mode: 'program', task: 't' },
      });
      fireEvent.change(await screen.findByTestId('wsp-rerun-support'), {
        target: { value: kind },
      });
      fireEvent.click(screen.getByTestId('wsp-rerun-action'));
      await waitFor(() => expect(writes()).toHaveLength(1));
      expect(writes()[0]).toEqual({
        method: 'POST',
        path: `/api/v1/wsp/programs/${PROGRAM}/rerun`,
        body: { support_set: { kind } },
      });
    },
  );

  it('offers no rerun on a session run', async () => {
    mount({ status: 'completed', program_sha256: null });
    await screen.findByTestId('wsp-run-actions');
    expect(screen.queryByTestId('wsp-rerun-action')).toBeNull();
  });
});

const NPZ = new Uint8Array([1, 2, 3, 250]);
const NPZ_B64 = btoa(String.fromCharCode(...NPZ));

function servePatch(candidateId: string, text: string): void {
  const base = `/api/v1/wsp/candidates/${candidateId}/patch`;
  answers[`GET ${base}/patch.json`] = () =>
    new Response(text, { status: 200, headers: { 'content-type': 'application/json' } });
  answers[`GET ${base}/edit.npz`] = () =>
    new Response(NPZ, { status: 200, headers: { 'content-type': 'application/octet-stream' } });
}

describe('Verify patch and Stack lineage (FR-PW4-22, 23)', () => {
  it('verify fetches the two stored files and posts them as served', async () => {
    servePatch('wspc_0000000000a1', '{"patch":"one"}');
    answers['POST /api/v1/wsp/patches/verify'] = () =>
      json({
        verified: true,
        patch_sha256: '1'.repeat(64),
        content_sha256: '9'.repeat(64),
        changed_entries_total: 1,
        tensors: [{ name: 'weight', edited_sha256: '8'.repeat(64), changed_entries: 1 }],
      });
    mount({
      status: 'completed',
      candidate_id: 'wspc_0000000000a1',
      lineage: { ...WSP_RUN_DOCUMENT.lineage, chain: ['1'.repeat(64)] } as never,
    });
    fireEvent.click(await screen.findByTestId('wsp-verify-action'));
    expect(await screen.findByTestId('wsp-verify-result')).toBeTruthy();
    expect(writes()).toEqual([
      {
        method: 'GET',
        path: '/api/v1/wsp/candidates/wspc_0000000000a1/patch/patch.json',
        body: undefined,
      },
      {
        method: 'GET',
        path: '/api/v1/wsp/candidates/wspc_0000000000a1/patch/edit.npz',
        body: undefined,
      },
      {
        method: 'POST',
        path: '/api/v1/wsp/patches/verify',
        body: {
          bundle_sha256: BUNDLE,
          patch: { patch_json: '{"patch":"one"}', edit_npz_base64: NPZ_B64 },
        },
      },
    ]);
    expect(screen.queryByTestId('wsp-stack-action')).toBeNull();
  });

  it('stack reads the lineage, fetches each patch in lineage order and posts them in order', async () => {
    answers['GET /api/v1/wsp/candidates/wspc_0000000000a2/lineage'] = () =>
      json({
        candidate_id: 'wspc_0000000000a2',
        bundle_sha256: BUNDLE,
        steps: [
          {
            candidate_id: 'wspc_0000000000a1',
            run_id: 'r1',
            parent: { kind: 'bundle', ref: BUNDLE },
            patch_sha256: '1'.repeat(64),
          },
          {
            candidate_id: 'wspc_0000000000a2',
            run_id: 'r2',
            parent: { kind: 'candidate', ref: 'wspc_0000000000a1' },
            patch_sha256: '2'.repeat(64),
          },
        ],
      });
    servePatch('wspc_0000000000a1', 'first');
    servePatch('wspc_0000000000a2', 'second');
    answers['POST /api/v1/wsp/patches/stack'] = () =>
      json({
        no_change: false,
        patch: { patch_json: 'INLINE', edit_npz_base64: 'AAAA' },
        patch_sha256: '3'.repeat(64),
        content_sha256: '4'.repeat(64),
      });
    mount({
      status: 'completed',
      candidate_id: 'wspc_0000000000a2',
      lineage: { ...WSP_RUN_DOCUMENT.lineage, chain: ['1'.repeat(64), '2'.repeat(64)] } as never,
    });
    fireEvent.click(await screen.findByTestId('wsp-stack-action'));
    const result = await screen.findByTestId('wsp-stack-result');
    expect(result.textContent).not.toContain('INLINE');
    expect(
      sent
        .filter((s) => s.path.includes('/candidates/') || s.path.includes('/patches/'))
        .map((s) => `${s.method} ${s.path}`),
    ).toEqual([
      'GET /api/v1/wsp/candidates/wspc_0000000000a2/lineage',
      'GET /api/v1/wsp/candidates/wspc_0000000000a1/patch/patch.json',
      'GET /api/v1/wsp/candidates/wspc_0000000000a1/patch/edit.npz',
      'GET /api/v1/wsp/candidates/wspc_0000000000a2/patch/patch.json',
      'GET /api/v1/wsp/candidates/wspc_0000000000a2/patch/edit.npz',
      'POST /api/v1/wsp/patches/stack',
    ]);
    const body = sent[sent.length - 1]!.body as { patches: { patch_json: string }[] };
    expect(body.patches.map((p) => p.patch_json)).toEqual(['first', 'second']);
    expect(screen.queryByTestId('wsp-verify-action')).toBeNull();
  });

  it('a stale stored file is refused by name and nothing is posted', async () => {
    answers['GET /api/v1/wsp/candidates/wspc_0000000000a1/patch/patch.json'] = () =>
      json({ error: { code: 'wsp_result_invalid', message: 'changed', details: {} } }, 422);
    mount({
      status: 'completed',
      candidate_id: 'wspc_0000000000a1',
      lineage: { ...WSP_RUN_DOCUMENT.lineage, chain: ['1'.repeat(64)] } as never,
    });
    fireEvent.click(await screen.findByTestId('wsp-verify-action'));
    expect(await screen.findByText(/wsp_result_invalid/)).toBeTruthy();
    expect(sent.filter((s) => s.method === 'POST')).toEqual([]);
  });
});

describe('Inspect weights (FR-PW4-24)', () => {
  it('posts exactly {bundle_sha256} and shows the served digest', async () => {
    answers['POST /api/v1/wsp/weight-ops/inspect'] = () =>
      json({ tensors: [{ name: 'weight' }] }, 200, { 'X-Content-SHA256': '7'.repeat(64) });
    mount({ status: 'completed' });
    fireEvent.click(await screen.findByTestId('wsp-inspect-action'));
    const result = await screen.findByTestId('wsp-inspect-result');
    expect(result.textContent).toContain('7'.repeat(64));
    expect(writes()).toEqual([
      { method: 'POST', path: '/api/v1/wsp/weight-ops/inspect', body: { bundle_sha256: BUNDLE } },
    ]);
  });

  // Train PW4 review (control U14): the screen could not send `cosine_with`, which the route and
  // forge_wsp_inspect_weights take.
  it('sends the typed cosine names as cosine_with, without blanks or repeats', async () => {
    answers['POST /api/v1/wsp/weight-ops/inspect'] = () =>
      json({ tensors: [] }, 200, { 'X-Content-SHA256': '7'.repeat(64) });
    mount({ status: 'completed' });
    fireEvent.change(await screen.findByTestId('wsp-inspect-cosine'), {
      target: { value: ' head.weight, head.bias  head.weight ' },
    });
    fireEvent.click(screen.getByTestId('wsp-inspect-action'));
    await screen.findByTestId('wsp-inspect-result');
    expect(writes()).toEqual([
      {
        method: 'POST',
        path: '/api/v1/wsp/weight-ops/inspect',
        body: { bundle_sha256: BUNDLE, cosine_with: ['head.weight', 'head.bias'] },
      },
    ]);
  });
});
