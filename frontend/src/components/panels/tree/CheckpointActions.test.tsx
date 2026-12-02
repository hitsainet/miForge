/**
 * A checkpoint row's Branch from here and Verify weights (ENH-014 PW4; FR-PW4-5, -6).
 *
 * Through the mounted `App` on the Checkpoints screen and the real `api/client.ts`, with `fetch`
 * stubbed at the HTTP boundary: removing either action from `TreeRow`, or its call line, turns
 * this red. The branch is followed into New run, whose defined body must carry `resume_from`
 * equal to the plan's checkpoint.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '@/App';
import { ThemeProvider } from '@/contexts/ThemeContext';

interface Sent {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
}

/** What New run's pickers read, so the screen the branch opens renders (as `NewRunForm.test`). */
const LISTINGS: Readonly<Record<string, unknown>> = {
  '/api/v1/run-types': { run_types: [], count: 0 },
  '/api/v1/packs': { packs: [] },
  '/api/v1/selectors': [],
  '/api/v1/models/sources': { modes: [], default: null },
  '/api/v1/signal-sources': { sources: [], count: 0, available: 0 },
};

let sent: Sent[];
let answers: Record<string, () => Response>;

const NODE = {
  name: 'run-a/step-20',
  kind: 'checkpoint',
  run_id: 'run-a',
  step: 20,
  domain: 'notary',
  domain_state: 'recorded',
  parent: { target: null, state: 'root' },
  base: null,
  merged: null,
  merged_verification: null,
  test: null,
  manifest_sha256: '0'.repeat(64),
  path: '/data/run-a/step-20',
  run_indexed: true,
};

/** An adapter trained against the checkpoint (as `CheckpointTreePage.count.test` builds one). */
const ADAPTER = {
  ...NODE,
  name: 'run-a/adapter-20',
  kind: 'adapter',
  run_id: 'run-b',
  domain: null,
  domain_state: 'not_in_kind',
  parent: null,
  base: { target: 'run-a/step-20', state: 'ok' },
  manifest_sha256: '1'.repeat(64),
  path: '/data/run-b/step-20',
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const PLAN = {
  plan: {
    run_id: 'run-b',
    source_run_id: 'run-a',
    step: 20,
    name: 'LFM2:run-a:step-20',
    parent: 'run-a/step-20',
    base_model: 'LFM2',
    is_branch: true,
    directory: '/data/run-a/step-20',
    weights_sha256: 'a'.repeat(64),
    optimizer: { state: 'fresh', reason: 'branch_has_new_run_id' },
    steps_with_trainer_state: [],
    config_hash_changed: null,
  },
  next_steps: [],
};

beforeEach(() => {
  window.localStorage.clear();
  sent = [];
  answers = {};
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    if (method !== 'GET') {
      sent.push({
        method,
        path: url.pathname,
        body: init?.body === undefined ? null : JSON.parse(String(init.body)),
      });
      const answer = answers[`${method} ${url.pathname}`];
      return Promise.resolve(answer === undefined ? json({}, 500) : answer());
    }
    if (url.pathname === '/api/v1/tree') {
      return Promise.resolve(
        json({
          nodes: [NODE, ADAPTER],
          edges: [],
          page: { limit: 2000, offset: 0, total: 2 },
          index_stale: [],
        }),
      );
    }
    const listing = LISTINGS[url.pathname];
    return Promise.resolve(json(listing === undefined ? {} : listing));
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

const open = () =>
  render(
    <ThemeProvider initialTheme="dark">
      <App initialScreen="checkpoints" />
    </ThemeProvider>,
  );

describe('[CheckpointActions] Verify weights (FR-PW4-6)', () => {
  it('should send one POST .../verify with no body and show both digests on a match', async () => {
    answers['POST /api/v1/runs/run-a/checkpoints/20/verify'] = () =>
      json({
        run_id: 'run-a',
        step: 20,
        match: true,
        expected: 'e'.repeat(64),
        actual: 'e'.repeat(64),
      });
    open();
    fireEvent.click(await screen.findByTestId('verify-run-a/step-20'));
    const result = await screen.findByTestId('verify-result-run-a/step-20');
    expect(result.textContent).toContain('e'.repeat(64));
    expect(sent).toEqual([
      { method: 'POST', path: '/api/v1/runs/run-a/checkpoints/20/verify', body: null },
    ]);
  });

  it('should render checkpoint_hash_mismatch with both digests and offer no repair', async () => {
    answers['POST /api/v1/runs/run-a/checkpoints/20/verify'] = () =>
      json(
        {
          error: {
            code: 'checkpoint_hash_mismatch',
            message: 'model.safetensors hashes to b…, but its manifest records a….',
            details: { expected: 'a'.repeat(64), actual: 'b'.repeat(64), directory: '/d' },
          },
        },
        409,
      );
    open();
    fireEvent.click(await screen.findByTestId('verify-run-a/step-20'));
    const failure = await screen.findByTestId('verify-failure-run-a/step-20');
    expect(failure.textContent).toContain('checkpoint_hash_mismatch');
    expect(failure.textContent).toContain('a'.repeat(64));
    expect(failure.textContent).toContain('b'.repeat(64));
    expect(screen.queryByTestId('verify-result-run-a/step-20')).toBeNull();
    expect(screen.queryByRole('button', { name: /repair/i })).toBeNull();
  });
});

describe('[CheckpointActions] Branch from here (FR-PW4-5)', () => {
  it('should send one branch POST with {run_id} and show the plan', async () => {
    answers['POST /api/v1/runs/run-a/checkpoints/20/branch'] = () => json(PLAN);
    open();
    fireEvent.click(await screen.findByTestId('branch-open-run-a/step-20'));
    expect(screen.getByTestId('branch-plan-run-a/step-20')).toBeDisabled();
    fireEvent.change(screen.getByTestId('branch-run-id-run-a/step-20'), {
      target: { value: 'run-b' },
    });
    fireEvent.click(screen.getByTestId('branch-plan-run-a/step-20'));
    const plan = await screen.findByTestId('branch-plan-result-run-a/step-20');
    expect(plan.textContent).toContain('run-b');
    expect(plan.textContent).toContain('fresh');
    expect(sent).toEqual([
      {
        method: 'POST',
        path: '/api/v1/runs/run-a/checkpoints/20/branch',
        body: { run_id: 'run-b' },
      },
    ]);
  });

  it("should open New run whose defined body resumes from the plan's checkpoint", async () => {
    answers['POST /api/v1/runs/run-a/checkpoints/20/branch'] = () => json(PLAN);
    answers['POST /api/v1/runs/define'] = () => json({ run_id: 'run-b' }, 202);
    open();
    fireEvent.click(await screen.findByTestId('branch-open-run-a/step-20'));
    fireEvent.change(screen.getByTestId('branch-run-id-run-a/step-20'), {
      target: { value: 'run-b' },
    });
    fireEvent.click(screen.getByTestId('branch-plan-run-a/step-20'));
    fireEvent.click(await screen.findByTestId('branch-define-run-a/step-20'));
    expect(await screen.findByTestId('branch-resume-from')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('start-run'));
    await waitFor(() => expect(sent.map((row) => row.path)).toContain('/api/v1/runs/define'));
    const defined = sent.filter((row) => row.path === '/api/v1/runs/define');
    expect(defined).toHaveLength(1);
    const body = defined[0]!.body as Record<string, Record<string, unknown>>;
    expect(body['model_source']?.['resume_from']).toEqual({ run_id: 'run-a', step: 20 });
    expect(body['model_source']?.['mode']).toBe('attach');
    expect(body['run_id']).toBe('run-b');
  });

  it('should offer neither action on an adapter row', async () => {
    open();
    const adapter = await screen.findByTestId('tree-row-run-a/adapter-20');
    expect(within(adapter).queryByText('Branch from here')).toBeNull();
    expect(within(adapter).queryByText('Verify weights')).toBeNull();
    // The checkpoint row beside it does offer both, so the absence is the kind's.
    const checkpoint = screen.getByTestId('tree-row-run-a/step-20');
    expect(within(checkpoint).getByText('Branch from here')).toBeInTheDocument();
    expect(within(checkpoint).getByText('Verify weights')).toBeInTheDocument();
    expect(sent).toEqual([]);
  });
});
