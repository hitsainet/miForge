/**
 * Defects 3 and 4 (2026-12-24), through the mounted App: the run view shows the run's
 * `stop_reason` and `stop_detail` in its status card, and an adapter run's adapters (step,
 * name, merge) rather than only "no checkpoint". Removing `<RunAdapters />` or the stop line
 * from `RunViewPage` turns this file red.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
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

const ADAPTER = (step: number) => ({
  name: `m:run-a:adapter-${step}`,
  run_id: 'run-a',
  step,
  domain: null,
  domain_state: 'asserted_null',
  domain_display: 'none',
  base_name: 'm:base:step-0',
  base_manifest_sha256: null,
  weights_sha256: 'd'.repeat(64),
  manifest_sha256: 'e'.repeat(64),
  adapter_config: null,
  optimizer: null,
  init: null,
  parts: null,
  test: null,
  retention: null,
  path: `/data/checkpoints/run-a/adapters/step-${String(step).padStart(6, '0')}`,
  created_at: '2026-12-24T00:00:00+00:00',
  math_fix_version: null,
  computed_before_label: null,
});

let originalFetch: typeof globalThis.fetch;
let posts: string[] = [];

function serve(): void {
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input.toString();
    const method = (init?.method ?? 'GET').toUpperCase();
    let body: unknown = {};
    if (method === 'POST') {
      posts.push(new URL(url, 'http://local').pathname);
      body = { note: 'The merge was queued.' };
    } else if (/\/checkpoints/.test(url)) {
      body = {
        run_id: 'run-a',
        checkpoints: [],
        latest_step: null,
        steps_on_disk: [],
        adapters: [ADAPTER(20), ADAPTER(10)],
        next_steps: [],
      };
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
      const steps = [10, 20].map((step) => ({
        step,
        loss: 1,
        grad_norm: null,
        learning_rate: null,
        wall_time_ms: null,
        batch_source_hashes: null,
      }));
      body = { run_id: 'run-a', steps, count: 2, limit: 200, next_before_step: null };
    } else if (/\/api\/v1\/runs\/run-a(\?|$)/.test(url)) {
      body = {
        run_id: 'run-a',
        status: 'completed',
        run_type: 'adapter',
        last_step: 20,
        cancel_requested_at: null,
        failure_code: null,
        heartbeat: HEARTBEAT,
        attachment: null,
        archived_at: null,
        stop_reason: 'watchlist_limit',
        stop_detail: 'Paris above 1.5 for 2 boundaries',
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

describe('[RunViewPage] stop reason and adapters', () => {
  it('shows stop_reason and stop_detail in the status card', async () => {
    serve();
    render(
      <ThemeProvider initialTheme="dark">
        <App initialScreen="run" initialParams={{ runId: 'run-a' }} />
      </ThemeProvider>,
    );
    const line = await screen.findByTestId('run-stop-reason');
    expect(line).toHaveTextContent('watchlist_limit');
    expect(screen.getByTestId('run-stop-detail')).toHaveTextContent(
      'Paris above 1.5 for 2 boundaries',
    );
  });

  it("lists an adapter run's adapters with step and name, and merges one with one POST", async () => {
    serve();
    render(
      <ThemeProvider initialTheme="dark">
        <App initialScreen="run" initialParams={{ runId: 'run-a' }} />
      </ThemeProvider>,
    );
    const card = await screen.findByTestId('run-adapters');
    expect(card).toHaveTextContent('m:run-a:adapter-20');
    expect(screen.getByTestId('run-adapter-10')).toHaveTextContent('step 10');
    const item = screen.getByTestId('run-adapter-20');
    fireEvent.click(item.querySelector('button')!);
    await waitFor(() => expect(posts).toEqual(['/api/v1/adapters/m:run-a:adapter-20/merge']));
    expect(await screen.findByText('The merge was queued.')).toBeInTheDocument();
    expect(screen.getByTestId('curve-adapter-saves')).toHaveTextContent('2 adapter save points');
  });
});
