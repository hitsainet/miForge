/**
 * The run page's Cancel run, Save now and Evaluate now (ENH-014 PW4; FR-PW4-1, -2, -3).
 *
 * Through the mounted `App` and the real `api/client.ts`, with `fetch` stubbed at the HTTP
 * boundary, so removing an action's JSX use in `RunViewPage` or its call line turns this red.
 * Each click is asserted by method, path, body and count; an action that must be absent is
 * asserted absent, with no request.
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

interface Sent {
  readonly method: string;
  readonly path: string;
  readonly body: string | null;
}

let originalFetch: typeof globalThis.fetch;
let sent: Sent[];
let record: Record<string, unknown>;

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function serve(initial: Record<string, unknown>, answers: Record<string, () => Response>): void {
  sent = [];
  record = {
    run_id: 'run-a',
    run_type: 'change',
    last_step: 5,
    cancel_requested_at: null,
    failure_code: null,
    heartbeat: HEARTBEAT,
    attachment: null,
    archived_at: null,
    ...initial,
  };
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    if (method !== 'GET') {
      sent.push({
        method,
        path: url.pathname,
        body: init?.body === undefined ? null : String(init.body),
      });
      const answer = answers[`${method} ${url.pathname}`];
      return Promise.resolve(answer === undefined ? json({}, 500) : answer());
    }
    const path = url.pathname;
    let body: unknown = {};
    if (/\/checkpoints/.test(path)) {
      body = { run_id: 'run-a', checkpoints: [], latest_step: null, steps_on_disk: [] };
    } else if (/\/scores/.test(path)) {
      body = {
        run_id: 'run-a',
        scores: [],
        test_every: 10,
        retention_every: 10,
        exposure_window_steps: 10,
        provider_discontinuities: [],
      };
    } else if (/\/batches/.test(path)) {
      body = { run_id: 'run-a', batches: [], count: 0, limit: 50, next_before: null };
    } else if (/\/steps/.test(path)) {
      body = { run_id: 'run-a', steps: [], count: 0, limit: 200, next_before_step: null };
    } else if (path === '/api/v1/runs/run-a') {
      body = record;
    }
    return Promise.resolve(json(body));
  }) as typeof globalThis.fetch;
}

beforeEach(() => {
  originalFetch = globalThis.fetch;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  act(() => useRunStore.getState().open(''));
});

const open = () =>
  render(
    <ThemeProvider initialTheme="dark">
      <App initialScreen="run" initialParams={{ runId: 'run-a' }} />
    </ThemeProvider>,
  );

const loaded = () => waitFor(() => expect(screen.getByTestId('run-liveness')).toBeInTheDocument());

const CANCELLED = {
  run_id: 'run-a',
  cancel_pending: true,
  cancel_requested_at: '2026-11-30T15:00:00+00:00',
  collapsed: false,
};

describe('[RunActions] Cancel run (FR-PW4-1)', () => {
  it.each([['running'], ['pending']])(
    'should send one POST /runs/{id}/cancel with no body for a %s run',
    async (status) => {
      serve(
        { status },
        {
          'POST /api/v1/runs/run-a/cancel': () => {
            record = { ...record, cancel_requested_at: CANCELLED.cancel_requested_at };
            return json(CANCELLED, 202);
          },
        },
      );
      open();
      fireEvent.click(await screen.findByRole('button', { name: 'Cancel run' }));
      // After the 202 the page re-reads the record and shows the existing "stop requested" line.
      expect(await screen.findByText(/A stop was requested at/)).toBeInTheDocument();
      expect(screen.getByText(/takes effect at the next step boundary/)).toBeInTheDocument();
      expect(sent).toEqual([{ method: 'POST', path: '/api/v1/runs/run-a/cancel', body: null }]);
      await waitFor(() => expect(screen.queryByRole('button', { name: 'Cancel run' })).toBeNull());
    },
  );

  it.each([['completed'], ['failed'], ['cancelled']])(
    'should offer no Cancel run for a %s run',
    async (status) => {
      serve({ status }, {});
      open();
      await loaded();
      expect(screen.queryByRole('button', { name: 'Cancel run' })).toBeNull();
      expect(sent).toEqual([]);
    },
  );

  it('should offer no Cancel run once a stop is requested', async () => {
    serve({ status: 'running', cancel_requested_at: '2026-11-30T15:00:00+00:00' }, {});
    open();
    await loaded();
    expect(screen.queryByRole('button', { name: 'Cancel run' })).toBeNull();
  });

  it('should render run_not_stoppable as a refusal, not a success', async () => {
    serve(
      { status: 'running' },
      {
        'POST /api/v1/runs/run-a/cancel': () =>
          json(
            {
              error: {
                code: 'run_not_stoppable',
                message: "Run 'run-a' is already completed, so there is nothing to stop.",
                details: { status: 'completed' },
              },
            },
            409,
          ),
      },
    );
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Cancel run' }));
    const failure = await screen.findByTestId('run-cancel-failure');
    expect(failure.textContent).toContain('run_not_stoppable');
    expect(screen.queryByText(/A stop was requested at/)).toBeNull();
    expect(sent).toHaveLength(1);
  });
});

describe('[RunActions] Save now (FR-PW4-2)', () => {
  const answer = (count: number) => () =>
    json(
      {
        run_id: 'run-a',
        accepted: true,
        pending_save: {
          run_id: 'run-a',
          requested_at: '2026-11-30T15:00:00+00:00',
          request_count: count,
        },
      },
      202,
    );

  it('should send one POST /runs/{id}/checkpoints with no body and show the pending save', async () => {
    serve({ status: 'running' }, { 'POST /api/v1/runs/run-a/checkpoints': answer(1) });
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Save now' }));
    const pending = await screen.findByTestId('run-save-pending');
    expect(pending.textContent).toContain('next step boundary');
    expect(sent).toEqual([{ method: 'POST', path: '/api/v1/runs/run-a/checkpoints', body: null }]);
  });

  it('should say a collapsed request joined the save already pending (E-12)', async () => {
    serve({ status: 'running' }, { 'POST /api/v1/runs/run-a/checkpoints': answer(2) });
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Save now' }));
    expect((await screen.findByTestId('run-save-pending')).textContent).toContain(
      'already pending',
    );
  });

  it.each([['pending'], ['completed'], ['failed'], ['cancelled']])(
    'should offer no Save now for a %s run',
    async (status) => {
      serve({ status }, {});
      open();
      await loaded();
      expect(screen.queryByRole('button', { name: 'Save now' })).toBeNull();
      expect(sent).toEqual([]);
    },
  );
});

describe('[RunActions] Evaluate now (FR-PW4-3)', () => {
  const answer = () =>
    json({ run_id: 'run-a', step: 5, out_of_cadence: true, evaluation: {} }, 200);

  it.each([
    ['both', ['test', 'retention']],
    ['test', ['test']],
    ['retention', ['retention']],
  ])('should send exactly {kinds} for the choice %s', async (choice, kinds) => {
    serve({ status: 'completed' }, { 'POST /api/v1/runs/run-a/evaluate': answer });
    open();
    fireEvent.change(await screen.findByTestId('run-evaluate-kinds'), {
      target: { value: choice },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Evaluate now' }));
    expect((await screen.findByTestId('run-evaluate-done')).textContent).toContain('step 5');
    expect(sent).toEqual([
      { method: 'POST', path: '/api/v1/runs/run-a/evaluate', body: JSON.stringify({ kinds }) },
    ]);
  });

  it.each([
    [
      {
        scored: false,
        status: 'pending',
        requested_at: '2026-12-19T00:00:00+00:00',
        refused: null,
        scores: [],
      },
      'requested',
    ],
    [
      {
        scored: false,
        status: 'refused',
        requested_at: null,
        refused: { code: 'watchlist_run_not_training', message: 'The run is completed.' },
        scores: [],
      },
      'watchlist_run_not_training',
    ],
  ])('should say what became of the watchlist score (027 FR-027.9)', async (watchlist, says) => {
    serve(
      { status: 'running' },
      {
        'POST /api/v1/runs/run-a/evaluate': () =>
          json({ run_id: 'run-a', step: 5, out_of_cadence: true, evaluation: {}, watchlist }, 200),
      },
    );
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Evaluate now' }));
    expect((await screen.findByTestId('run-evaluate-watchlist')).textContent).toContain(says);
  });

  it('should say nothing of a watchlist the run does not have', async () => {
    serve({ status: 'running' }, { 'POST /api/v1/runs/run-a/evaluate': answer });
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Evaluate now' }));
    await screen.findByTestId('run-evaluate-done');
    expect(screen.queryByTestId('run-evaluate-watchlist')).toBeNull();
  });

  it('should offer no Evaluate now for a pending run', async () => {
    serve({ status: 'pending', last_step: null }, {});
    open();
    await loaded();
    expect(screen.queryByRole('button', { name: 'Evaluate now' })).toBeNull();
  });

  it('should render a refusal by its code', async () => {
    serve(
      { status: 'running' },
      {
        'POST /api/v1/runs/run-a/evaluate': () =>
          json({ error: { code: 'provider_unavailable', message: 'down', details: {} } }, 409),
      },
    );
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Evaluate now' }));
    expect(await screen.findByText(/provider_unavailable/)).toBeInTheDocument();
    expect(screen.queryByTestId('run-evaluate-done')).toBeNull();
  });
});
