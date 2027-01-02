/**
 * Re-verdicts on the run page (016 FTASKS 30.8): rendered by the mounted `WspRunPage` for a run
 * with a stored verdict, with `fetch` stubbed under the real `api/client.ts`, so removing the
 * section from the page, or a button's call, turns a test here red.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import type { WspProgress, WspReverdict, WspRunDocument } from '@/api/wsp';
import { WSP_RUN_DOCUMENT, WSP_RUN_ID, WSP_RUN_PROGRESS } from '@/testing/stubBackend';
import { WspRunPage } from './WspRunPage';
import { reverdictLine } from './WspReverdict';

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });
const BASE = `/api/v1/wsp/runs/${WSP_RUN_ID}`;

const REVERDICT: WspReverdict = {
  reverdict_id: 'wspr_0123456789ab',
  recorded: true,
  run_id: WSP_RUN_ID,
  verdict_id: 'wspv_0123456789ab',
  supersedes: 'wspv_0123456789ab',
  original_value: 'not_significant',
  previous_value: 'not_significant',
  value: 'mixed',
  moved: true,
  reasons: ['eval:recall_at_bar_worse_than_threshold_recut'],
  mixed_guards: ['recall_at_bar:eval'],
  not_reevaluated: [{ rule: 'grouped_resample', why: 'needs new draws' }],
  requested_by: 'operator',
  created_at: '2026-12-20T00:00:00Z',
};

let sent: { method: string; path: string }[];
let originalFetch: typeof globalThis.fetch;

const json = (value: unknown, status = 200): Response =>
  new Response(JSON.stringify(value), {
    status,
    headers: { 'content-type': 'application/json' },
  });

beforeEach(() => {
  sent = [];
  originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    sent.push({ method, path: url.pathname });
    if (url.pathname === `${BASE}/reverdicts` && method === 'GET') {
      const recorded = sent.some((s) => s.method === 'POST');
      return json({ items: recorded ? [REVERDICT] : [], count: recorded ? 1 : 0 });
    }
    if (url.pathname === `${BASE}/reverdicts`) return json(REVERDICT, 201);
    if (url.pathname === `${BASE}/reverdict`) {
      return json({ ...REVERDICT, reverdict_id: null, recorded: false });
    }
    return json({});
  }) as typeof fetch;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function mount() {
  const run = {
    ...(WSP_RUN_DOCUMENT as unknown as WspRunDocument),
    candidate_id: 'wspc_0123456789ab',
    verdict: { verdict_id: 'wspv_0123456789ab', value: 'not_significant', per_set: [] },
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

describe('Re-verdicts (016 FTASKS 30.8)', () => {
  it('is on the run page and lists the recorded ones', async () => {
    mount();
    await screen.findByTestId('wsp-run-reverdicts');
    await waitFor(() => expect(sent).toContainEqual({ method: 'GET', path: `${BASE}/reverdicts` }));
  });

  it('previews with one GET and stores nothing', async () => {
    mount();
    fireEvent.click(await screen.findByTestId('wsp-reverdict-preview-action'));
    expect(await screen.findByTestId('wsp-run-reverdict-preview')).toBeTruthy();
    expect(sent.filter((s) => s.method === 'POST')).toEqual([]);
    expect(sent).toContainEqual({ method: 'GET', path: `${BASE}/reverdict` });
  });

  it('records with one POST and shows the new record', async () => {
    mount();
    fireEvent.click(await screen.findByTestId('wsp-reverdict-record-action'));
    expect(await screen.findByTestId('wsp-run-reverdict-item')).toBeTruthy();
    expect(sent.filter((s) => s.method === 'POST')).toEqual([
      { method: 'POST', path: `${BASE}/reverdicts` },
    ]);
  });

  it('reads the move and the guards out', () => {
    expect(reverdictLine(REVERDICT)).toBe(
      'not_significant → mixed; mixed guards: recall_at_bar:eval',
    );
    expect(reverdictLine({ ...REVERDICT, moved: false, value: 'improved', mixed_guards: [] })).toBe(
      'improved (unchanged)',
    );
  });
});
