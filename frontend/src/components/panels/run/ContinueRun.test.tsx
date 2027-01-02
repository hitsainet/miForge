/**
 * The run view offers "Continue" for an attached run that ended, and submits it (D52).
 *
 * Through the real `App` and the real fetch path, stubbed at the HTTP boundary - so removing
 * the run view's mount, or the API call, turns it red. The POST is asserted by URL, body and
 * count.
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

interface Posted {
  readonly url: string;
  readonly body: unknown;
}

let originalFetch: typeof globalThis.fetch;
let posts: Posted[];
let impactReads: string[] = [];

/** What the attach makes stale (024 FR-024.9), as the backend's route answers it. */
const IMPACT = {
  state: 'unknown',
  reason: 'miserver_not_configured',
  watchlists: null,
  profiles: null,
  observed_at: '2026-12-09T21:00:00+00:00',
  sentence:
    "miForge could not read miServer's J-Lens state: miserver_not_configured. Staleness is " +
    'still enforced in miServer and miWorkbench.',
  next_steps: [],
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const PLAN = {
  run_status: 'failed',
  plan: {
    run_id: 'run-a',
    source_run_id: 'run-a',
    step: 100,
    name: 'LFM2:run-a:step-100',
    parent: 'run-a',
    base_model: 'LFM2',
    is_branch: false,
    directory: '/x',
    weights_sha256: 'a'.repeat(64),
    optimizer: { state: 'restored', reason: 'trainer_state_restored' },
    steps_with_trainer_state: [50, 100],
    config_hash_changed: null,
  },
  next_steps: [],
};

function serve(record: Record<string, unknown>, answer: () => Response): void {
  posts = [];
  impactReads = [];
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input.toString();
    if (init?.method === 'POST') {
      const body = JSON.parse(String(init.body ?? 'null')) as { submit?: boolean } | null;
      posts.push({ url, body });
      // The plan (`submit: false`) answers 200 with the plan; only a submit reaches `answer`.
      return Promise.resolve(body?.submit === true ? answer() : json(PLAN));
    }
    let body: unknown = {};
    if (url.startsWith('/api/v1/jlens/impact')) {
      impactReads.push(url);
      body = IMPACT;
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
    } else if (/\/steps/.test(url)) {
      body = { run_id: 'run-a', steps: [], count: 0, limit: 200, next_before_step: null };
    } else if (/\/api\/v1\/runs\/run-a(\?|$)/.test(url)) {
      body = {
        run_id: 'run-a',
        run_type: 'change',
        last_step: 5,
        cancel_requested_at: null,
        failure_code: null,
        heartbeat: HEARTBEAT,
        attachment: null,
        ...record,
      };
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

const SUBMITTED = {
  submitted: true,
  run_status: 'pending',
  plan: {
    step: 100,
    name: 'LFM2:run-a:step-100',
    optimizer: { state: 'restored', reason: 'trainer_state_restored' },
  },
  resume: { superseded_steps: { first: 101, last: 103 } },
};

describe('[ContinueRun]', () => {
  it('should submit a continue for an attached run that failed', async () => {
    serve({ status: 'failed', acquisition_mode: 'attach' }, () => json(SUBMITTED, 202));
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Plan a continue' }));
    const button = await screen.findByRole('button', { name: 'Continue from the last save' });
    fireEvent.click(button);
    await waitFor(() => expect(screen.getByTestId('continue-submitted')).toBeInTheDocument());
    expect(posts).toEqual([
      { url: '/api/v1/runs/run-a/continue', body: { submit: false } },
      { url: '/api/v1/runs/run-a/continue', body: { submit: true } },
    ]);
    expect(screen.getByTestId('continue-submitted').textContent).toContain(
      'Steps 101–103 of the previous attempt are superseded',
    );
  });

  it('should show what the continue makes stale above its submit (024 FR-024.9)', async () => {
    serve({ status: 'failed', acquisition_mode: 'attach' }, () => json(SUBMITTED, 202));
    open();
    expect(screen.queryByTestId('jlens-impact-panel')).toBeNull();
    fireEvent.click(await screen.findByRole('button', { name: 'Plan a continue' }));
    const panel = await screen.findByTestId('jlens-impact-panel');
    await waitFor(() =>
      expect(screen.getByTestId('jlens-impact-unknown')).toHaveTextContent(
        'miserver_not_configured',
      ),
    );
    expect(impactReads).toEqual(['/api/v1/jlens/impact']);
    const button = screen.getByRole('button', { name: 'Continue from the last save' });
    expect(panel.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('should show the served-model refusal by name, with the operator action', async () => {
    serve({ status: 'failed', acquisition_mode: 'attach' }, () =>
      json(
        {
          error: {
            code: 'run_definition_invalid',
            message: 'This run definition has 1 problem(s): resume_served_model_mismatch.',
            details: {
              failures: [
                {
                  step: 'budget',
                  code: 'resume_served_model_mismatch',
                  message: 'The model miServer is serving is not checkpoint LFM2:run-a:step-100.',
                  details: {
                    operator_action: {
                      call: 'POST /api/weights/load',
                      body: { name: 'LFM2:run-a:step-100' },
                    },
                  },
                },
              ],
            },
          },
        },
        400,
      ),
    );
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Plan a continue' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Continue from the last save' }));
    const nested = await screen.findByTestId('continue-failure');
    expect(nested.textContent).toContain('resume_served_model_mismatch');
    expect(nested.textContent).toContain('POST /api/weights/load');
    expect(posts).toHaveLength(2);
  });

  it('should send exactly one plan request, with submit false, when the plan opens (FR-PW4-4)', async () => {
    serve({ status: 'failed', acquisition_mode: 'attach' }, () => json(SUBMITTED, 202));
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Plan a continue' }));
    const plan = await screen.findByTestId('continue-plan');
    expect(plan.textContent).toContain('From step 100');
    expect(plan.textContent).toContain('trainer_state_restored');
    expect(plan.textContent).toContain('Steps with trainer state: 50, 100');
    expect(posts).toEqual([{ url: '/api/v1/runs/run-a/continue', body: { submit: false } }]);
  });

  it.each([
    ['a failed load run', { status: 'failed', acquisition_mode: 'load' }],
    ['a record from an older backend', { status: 'failed' }],
    ['a cancelled attached run', { status: 'cancelled', acquisition_mode: 'attach' }],
  ])('should show the plan but no submit for %s', async (_label, record) => {
    serve(record, () => json(SUBMITTED, 202));
    open();
    fireEvent.click(await screen.findByRole('button', { name: 'Plan a continue' }));
    expect(await screen.findByTestId('continue-not-submittable')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Continue from the last save' })).toBeNull();
    expect(posts).toEqual([{ url: '/api/v1/runs/run-a/continue', body: { submit: false } }]);
  });

  it('should offer neither the plan nor the submit for a running run', async () => {
    serve({ status: 'running', acquisition_mode: 'attach' }, () => json(SUBMITTED, 202));
    open();
    await waitFor(() => expect(screen.getByTestId('run-liveness')).toBeInTheDocument());
    expect(screen.queryByRole('button', { name: 'Plan a continue' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Continue from the last save' })).toBeNull();
    expect(posts.filter((p) => p.url.endsWith('/continue'))).toEqual([]);
  });
});
