/**
 * Feature 027: the run page mounts the watchlist panel, which reads
 * GET /runs/{id}/watchlist-scores once (the route forge_get_watchlist_scores reads). Through the
 * real App, so removing the mount from RunViewPage turns this red.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { act, render, screen } from '@testing-library/react';
import { App } from '@/App';
import { ThemeProvider } from '@/contexts/ThemeContext';
import { useRunStore } from '@/stores/runStore';

const asked: string[] = [];
let originalFetch: typeof globalThis.fetch;

beforeEach(() => {
  originalFetch = globalThis.fetch;
  // Minimal valid bodies; this test is about navigation, not data.
  asked.length = 0;
  globalThis.fetch = ((input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input.toString();
    asked.push(url);
    let body: unknown = {};
    if (/\/watchlist-scores/.test(url)) {
      body = {
        run_id: 'run-a',
        pin: null,
        refused: { code: 'watchlist_scores_not_configured', message: 'No activation source.' },
        concepts: [],
        legend: 'read through the lens of the starting weights',
      };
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
        status: 'completed',
        run_type: 'change',
        last_step: 2,
        cancel_requested_at: null,
        failure_code: null,
        attachment: null,
        archived_at: null,
        heartbeat: {
          heartbeat_at: null,
          age_seconds: null,
          longest_gap_seconds: null,
          lapse_threshold_seconds: 300,
          lapsed: false,
        },
      };
    } else if (/\/api\/v1\/runs(\?|$)/.test(url)) {
      body = { items: [], total: 0 };
    }
    return Promise.resolve(
      new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  }) as typeof globalThis.fetch;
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

describe('[RunViewPage] watchlist panel', () => {
  it('reads the watchlist route once for the open run and shows its refusal by code', async () => {
    render(inTheme(<App initialScreen="run" initialParams={{ runId: 'run-a' }} />));
    expect(await screen.findByTestId('watchlist-refused')).toHaveTextContent(
      'watchlist_scores_not_configured',
    );
    const reads = asked.filter((url) => /\/api\/v1\/runs\/run-a\/watchlist-scores/.test(url));
    expect(reads).toHaveLength(1);
  });
});
