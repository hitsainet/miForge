/**
 * The worker's start-up phases on the run view (2026-12-26), through the mounted App - so
 * removing `<StartPhasesRow />` from `RunViewPage` turns this file red.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import { App } from '@/App';
import { ThemeProvider } from '@/contexts/ThemeContext';
import { useRunStore } from '@/stores/runStore';

const HEARTBEAT = {
  heartbeat_at: null,
  age_seconds: null,
  longest_gap_seconds: null,
  lapse_threshold_seconds: 300,
  lapsed: false,
};

let originalFetch: typeof globalThis.fetch;
let posts: string[] = [];

let lastStep: number | null = null;
let startPhases: unknown = null;

function serve(status: string, archivedAt: string | null): void {
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input.toString();
    const method = (init?.method ?? 'GET').toUpperCase();
    let body: unknown = {};
    if (method === 'POST') {
      posts.push(new URL(url, 'http://local').pathname);
      body = { run_id: 'run-a', status, archived: false, archived_at: null, changed: true };
    } else if (/\/api\/v1\/parts(\?|$)/.test(url)) {
      body = {
        items: [
          {
            id: 'part-9',
            part_kind: 'retention_set',
            source: 'midataworks_contract',
            contract_reference: { type: 'retention_set', name: 'general', version: '1' },
            rendered: 'retention_set/general@1',
            dataset: 'general',
            version_number: 1,
            row_count: 0,
            caveats: [],
            licence_classes: [],
            imported_at: '2026-10-18T00:00:56+00:00',
            archived_at: null,
          },
        ],
        total: 1,
      };
    } else if (/\/api\/v1\/packs(\?|$)/.test(url)) {
      body = { packs: [] };
    } else if (/\/checkpoints/.test(url)) {
      body = { run_id: 'run-a', checkpoints: [], latest_step: null, steps_on_disk: [] };
    } else if (/\/scores/.test(url)) {
      body = {
        run_id: 'run-a',
        scores: [],
        test_every: 10,
        retention_every: 10,
        exposure_window_steps: 10,
        provider_discontinuities: [],
      };
    } else if (/\/batches/.test(url)) {
      body = { run_id: 'run-a', batches: [], count: 0, limit: 50, next_before: null };
    } else if (/\/api\/v1\/runs\/run-a\/steps/.test(url)) {
      body = { run_id: 'run-a', steps: [], count: 0, limit: 200, next_before_step: null };
    } else if (/\/api\/v1\/runs\/run-a(\?|$)/.test(url)) {
      body = {
        run_id: 'run-a',
        status,
        run_type: 'change',
        last_step: lastStep,
        start_phases: startPhases,
        cancel_requested_at: null,
        failure_code: null,
        heartbeat: HEARTBEAT,
        attachment: null,
        archived_at: archivedAt,
        peak_memory: {
          allocated_bytes: 1,
          reserved_bytes: 2,
          allocated_gib: 15.8,
          reserved_gib: 16.5,
        },
      };
    }
    return Promise.resolve(
      new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  }) as typeof globalThis.fetch;
}

beforeEach(() => {
  originalFetch = globalThis.fetch;
  posts = [];
  window.localStorage.clear();
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  act(() => useRunStore.getState().open(''));
  window.localStorage.clear();
});

const inTheme = (element: React.ReactElement) => (
  <ThemeProvider initialTheme="dark">{element}</ThemeProvider>
);

describe('[RunViewPage] start-up phases', () => {
  it('should show the phase the worker is in before step 1, and every phase in order', async () => {
    lastStep = null;
    startPhases = [
      { phase: 'verifying_checkpoint', at: '2026-12-26T12:00:00+00:00' },
      { phase: 'loading_model_and_tokenizer', at: '2026-12-26T12:00:01+00:00' },
    ];
    serve('running', null);
    render(inTheme(<App initialScreen="run" initialParams={{ runId: 'run-a' }} />));
    expect(await screen.findByTestId('run-start-phase-current')).toHaveTextContent(
      'Starting: loading the model and tokenizer',
    );
    const items = screen.getByTestId('run-start-phase-list').querySelectorAll('li');
    expect(items).toHaveLength(2);
    expect(items[0]).toHaveTextContent('verifying the checkpoint');
  });

  it('should drop the current-phase line once a step has landed, and show nothing with no phases', async () => {
    lastStep = 3;
    startPhases = [{ phase: 'taking_steps', at: '2026-12-26T12:05:00+00:00' }];
    serve('running', null);
    const first = render(inTheme(<App initialScreen="run" initialParams={{ runId: 'run-a' }} />));
    await screen.findByTestId('run-start-phases');
    expect(screen.queryByTestId('run-start-phase-current')).toBeNull();
    first.unmount();
    act(() => useRunStore.getState().open(''));

    startPhases = null;
    serve('pending', null);
    render(inTheme(<App initialScreen="run" initialParams={{ runId: 'run-a' }} />));
    await screen.findByTestId('run-liveness');
    expect(screen.queryByTestId('run-start-phases')).toBeNull();
  });
});
