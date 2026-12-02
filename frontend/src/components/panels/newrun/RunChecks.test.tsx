/**
 * New run's provider check, source check and Acquire only (ENH-014 PW4; FR-PW4-7, -8, -9).
 *
 * The mounted `NewRunForm` and the real `api/client.ts`, with `fetch` stubbed at the HTTP
 * boundary: removing a check's JSX use or its call line turns this red. Each click is asserted by
 * method, path, body and count, and nothing is sent while there is nothing to check.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { NewRunForm } from './NewRunForm';
import { NavigationProvider } from '@/contexts/NavigationContext';
import { choose } from '@/components/common/pickerTestKit';

interface Sent {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
}

const LISTINGS: Readonly<Record<string, unknown>> = {
  '/api/v1/run-types': {
    run_types: [{ name: 'change', stored_as: 'change', changes: 'everything' }],
    count: 1,
  },
  '/api/v1/packs': { packs: [] },
  '/api/v1/selectors': [],
  '/api/v1/models/sources': {
    modes: [
      {
        mode: 'load',
        available: true,
        default: true,
        reason: null,
        message: null,
        capabilities_unavailable: [],
        sources: ['local_dir'],
      },
    ],
    default: 'load',
  },
  '/api/v1/signal-sources': {
    sources: [
      {
        name: 'sft',
        summary: 'Supervised pairs',
        available: true,
        unavailable_reason: null,
        objective: 'sft',
        requires: {
          part_kind: 'training_pairs',
          selector: false,
          grader: false,
          generation_provider: false,
        },
      },
    ],
    count: 1,
    available: 1,
  },
  '/api/v1/providers': {
    providers: [
      {
        name: 'millm',
        kind: 'http',
        model: 'LFM2',
        base_url: 'http://x',
        available: true,
        unavailable_reason: null,
        capabilities: ['generate'],
        judge_eligible: true,
      },
    ],
    judge_eligible: ['millm'],
    capability_vocabulary: ['generate'],
  },
};

let sent: Sent[];
let answers: Record<string, () => Response>;

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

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
    const listing = LISTINGS[url.pathname];
    return Promise.resolve(json(listing === undefined ? {} : listing));
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

const mount = () =>
  render(
    <NavigationProvider initialScreen="new-run">
      <NewRunForm />
    </NavigationProvider>,
  );

describe('[RunChecks] provider check (FR-PW4-7)', () => {
  it('should send one POST naming the picked provider and show what answered', async () => {
    answers['POST /api/v1/providers/millm/check'] = () =>
      json({
        name: 'millm',
        identity: { kind: 'http', model: 'LFM2', base_url: 'http://x', engine_version: null },
        capabilities: ['generate'],
        available: true,
        completion_chars: 12,
      });
    mount();
    expect(await screen.findByTestId('provider-check')).toBeDisabled();
    await choose('provider-check-select', 'millm');
    await userEvent.click(screen.getByTestId('provider-check'));
    const result = await screen.findByTestId('provider-check-result');
    expect(result.textContent).toContain('12-character completion');
    expect(sent).toEqual([{ method: 'POST', path: '/api/v1/providers/millm/check', body: null }]);
  });

  it('should send nothing while no provider is picked', async () => {
    mount();
    const button = await screen.findByTestId('provider-check');
    await userEvent.click(button);
    expect(button).toBeDisabled();
    expect(sent).toEqual([]);
  });

  it('should render the refusal by its code', async () => {
    answers['POST /api/v1/providers/millm/check'] = () =>
      json({ error: { code: 'provider_unavailable', message: 'down', details: {} } }, 409);
    mount();
    await choose('provider-check-select', 'millm');
    await userEvent.click(screen.getByTestId('provider-check'));
    expect((await screen.findByTestId('provider-check-failure')).textContent).toContain(
      'provider_unavailable',
    );
    expect(screen.queryByTestId('provider-check-result')).toBeNull();
  });
});

describe('[RunChecks] source check (FR-PW4-8)', () => {
  it("should send one preflight whose body is the step's source and nothing else", async () => {
    answers['POST /api/v1/signal-sources/preflight'] = () =>
      json({
        source: 'sft',
        objective: 'sft',
        batch_size: 8,
        parts: [],
        selector: null,
        grader: null,
        group_size: null,
        groups_per_batch: null,
      });
    mount();
    expect(await screen.findByTestId('source-check')).toBeDisabled();
    await choose('signal-source-select', 'sft');
    await userEvent.click(screen.getByTestId('source-check'));
    expect((await screen.findByTestId('source-check-result')).textContent).toContain(
      'batches of 8',
    );
    expect(sent).toEqual([
      {
        method: 'POST',
        path: '/api/v1/signal-sources/preflight',
        body: { spec: { source: 'sft' } },
      },
    ]);
  });

  it('should render a refusal by its code', async () => {
    answers['POST /api/v1/signal-sources/preflight'] = () =>
      json({ error: { code: 'part_missing', message: 'no part', details: {} } }, 422);
    mount();
    await choose('signal-source-select', 'sft');
    await userEvent.click(await screen.findByTestId('source-check'));
    expect((await screen.findByTestId('source-check-failure')).textContent).toContain(
      'part_missing',
    );
  });
});

describe('[RunChecks] Acquire only (FR-PW4-9)', () => {
  const SUMMARY = {
    run_id: 'run-load',
    acquisition: {
      mode: 'load',
      source: {
        path: '/models/x',
        repo: null,
        revision_requested: null,
        revision_resolved: null,
        architecture: 'Lfm2ForCausalLM',
      },
      mode_available: true,
      mode_unavailable_reason: null,
      seed: null,
    },
    optimizer: { name: 'adamw', state_precision: '8bit', config_hash: 'c'.repeat(64) },
    run_config: {},
    gpu: { request: 'auto', uuid: 'GPU-1', name: 'RTX 3090' },
  };

  it('should send one POST /runs with the acquisition keys only', async () => {
    answers['POST /api/v1/runs'] = () => json(SUMMARY, 202);
    mount();
    await userEvent.type(await screen.findByTestId('optimizer-batchSize'), '8');
    await userEvent.type(screen.getByTestId('cadence-save'), '100');
    await choose('signal-source-select', 'sft');
    await userEvent.type(screen.getByTestId('run-id-field'), 'run-load');
    await userEvent.click(screen.getByTestId('acquire-only-start'));
    const summary = await screen.findByTestId('acquire-only-summary');
    expect(summary.textContent).toContain('run-load');
    expect(summary.textContent).toContain('Lfm2ForCausalLM');
    expect(sent).toEqual([
      { method: 'POST', path: '/api/v1/runs', body: { batch_size: 8, run_id: 'run-load' } },
    ]);
    const body = sent[0]!.body as Record<string, unknown>;
    for (const key of ['run_type', 'pack', 'signal_source', 'cadences', 'stop_conditions']) {
      expect(key in body).toBe(false);
    }
  });

  it('should render a refusal and no summary', async () => {
    answers['POST /api/v1/runs'] = () =>
      json(
        { error: { code: 'run_config_invalid', message: 'learning_rate: missing', details: {} } },
        422,
      );
    mount();
    await userEvent.click(await screen.findByTestId('acquire-only-start'));
    await waitFor(() =>
      expect(screen.getByTestId('acquire-only-failure').textContent).toContain(
        'run_config_invalid',
      ),
    );
    expect(screen.queryByTestId('acquire-only-summary')).toBeNull();
    expect(sent).toHaveLength(1);
  });
});
