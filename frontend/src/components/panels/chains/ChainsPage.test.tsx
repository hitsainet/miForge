/**
 * The Chains screen (ENH-014 PW4; FR-PW4-15, -16) with `fetch` stubbed under the real
 * `api/client.ts`: the list and one chain, Stop chain (one POST; `already_terminal` shown), and
 * New chain (each stage validated, then one POST /chains whose body is the validated stages; one
 * stage cannot be created). Plus the mounted App: the Chains screen is reachable from its route.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import { ROUTES } from '@/config/routes';
import { ChainsPage } from './ChainsPage';
import { addStage, readStages, writeStages } from './chainStages';

const CHAIN = {
  chain_id: 'chain-1',
  name: 'curriculum',
  status: 'running',
  current_stage: 0,
  stage_count: 2,
  gpu_uuid: null,
  halt_code: null,
  halt_detail: null,
  created_at: null,
  updated_at: null,
  finished_at: null,
};
const STAGES = [
  {
    stage_index: 0,
    run_id: 'run-s0',
    advance_on: ['step_count'],
    started_at: null,
    finished_at: null,
    run_status: 'running',
    advance_decision: null,
  },
  {
    stage_index: 1,
    run_id: null,
    advance_on: ['loss_plateau'],
    started_at: null,
    finished_at: null,
    run_status: null,
    advance_decision: null,
  },
];

let sent: { method: string; path: string; body: unknown }[];
let originalFetch: typeof globalThis.fetch;
let stopAnswer: unknown;
let validity: boolean[];

beforeEach(() => {
  sent = [];
  validity = [true, true];
  stopAnswer = {
    chain_id: 'chain-1',
    action: 'halt',
    reason: 'operator',
    detail: null,
    stage_index: 0,
    requested_by: null,
    stage_stop: { run_id: 'run-s0', stop_pending: true },
  };
  writeStages([]);
  originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    const body = init?.body === undefined ? undefined : JSON.parse(String(init.body));
    sent.push({ method, path: url.pathname, body });
    const reply = (value: unknown, status = 200) =>
      new Response(JSON.stringify(value), {
        status,
        headers: { 'content-type': 'application/json' },
      });
    if (method === 'GET' && url.pathname === '/api/v1/chains') return reply({ chains: [CHAIN] });
    if (method === 'GET' && url.pathname === '/api/v1/chains/chain-1')
      return reply({ ...CHAIN, stages: STAGES });
    if (method === 'POST' && url.pathname === '/api/v1/chains/chain-1/stop')
      return reply(stopAnswer);
    if (method === 'POST' && url.pathname === '/api/v1/runs/validate') {
      const valid = validity.shift() ?? true;
      return reply({
        ok: valid,
        may_be_more_to_fix: false,
        steps_checked: [],
        failures: valid ? [] : [{ code: 'pack_incomplete', message: 'm' }],
        skipped: [],
        resolved: {},
      });
    }
    if (method === 'POST' && url.pathname === '/api/v1/chains')
      return reply({ ...CHAIN, chain_id: 'chain-2', stages: STAGES }, 202);
    return reply({});
  }) as typeof fetch;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  writeStages([]);
});

const posts = (path: string) => sent.filter((s) => s.method === 'POST' && s.path === path);

function mount(params: Record<string, string> = {}) {
  render(
    <NavigationProvider initialScreen="chains" initialParams={params}>
      <ChainsPage />
    </NavigationProvider>,
  );
}

describe('the Chains screen', () => {
  it('is a routed screen', () => {
    const row = ROUTES.find((route) => route.id === 'chains');
    expect(row?.element).toBe(ChainsPage);
    expect(row?.nav?.label).toBe('Chains');
  });

  it('lists chains and shows one chain’s stages, each run linked', async () => {
    mount({ chain: 'chain-1' });
    expect(await screen.findByTestId('chain-open-chain-1')).toBeTruthy();
    const stages = await screen.findByTestId('chain-stages');
    expect(stages.textContent).toContain('run-s0');
    expect(stages.textContent).toContain('not started');
  });

  it('Stop chain sends one POST and shows the stage stop', async () => {
    mount({ chain: 'chain-1' });
    fireEvent.click(await screen.findByTestId('chain-stop-action'));
    await screen.findByTestId('chain-stop-result');
    expect(posts('/api/v1/chains/chain-1/stop')).toEqual([
      { method: 'POST', path: '/api/v1/chains/chain-1/stop', body: undefined },
    ]);
  });

  it('a stage that had already finished is shown as already_terminal', async () => {
    stopAnswer = {
      ...(stopAnswer as object),
      stage_stop: { run_id: 'run-s0', already_terminal: true },
    };
    mount({ chain: 'chain-1' });
    fireEvent.click(await screen.findByTestId('chain-stop-action'));
    expect((await screen.findByTestId('chain-stop-result')).textContent).toContain(
      'already_terminal',
    );
  });

  it('validates every stage, then creates the chain with exactly those stages', async () => {
    addStage({ run_type: 'change', model_source: { model_id: 'a' } });
    addStage({ run_type: 'change', model_source: { model_id: 'b' } });
    mount();
    fireEvent.change(await screen.findByTestId('chain-name'), { target: { value: 'curriculum' } });
    fireEvent.click(screen.getByTestId('chain-stage-1-loss_plateau'));
    expect(screen.getByTestId('chain-create')).toHaveProperty('disabled', true);
    fireEvent.click(screen.getByTestId('chain-validate'));
    await waitFor(() =>
      expect(screen.getByTestId('chain-create')).toHaveProperty('disabled', false),
    );
    expect(posts('/api/v1/runs/validate').map((s) => s.body)).toEqual([
      { run_type: 'change', model_source: { model_id: 'a' } },
      { run_type: 'change', model_source: { model_id: 'b' } },
    ]);
    fireEvent.click(screen.getByTestId('chain-create'));
    await waitFor(() => expect(posts('/api/v1/chains')).toHaveLength(1));
    expect(posts('/api/v1/chains')[0]!.body).toEqual({
      name: 'curriculum',
      stages: [
        {
          definition: { run_type: 'change', model_source: { model_id: 'a' } },
          advance_on: ['step_count'],
        },
        {
          definition: { run_type: 'change', model_source: { model_id: 'b' } },
          advance_on: ['step_count', 'loss_plateau'],
        },
      ],
    });
    expect(readStages()).toEqual([]);
  });

  it('a failing stage is named with its code and nothing is created', async () => {
    validity = [true, false];
    addStage({ run_type: 'change' });
    addStage({ run_type: 'change' });
    mount();
    fireEvent.change(await screen.findByTestId('chain-name'), { target: { value: 'c' } });
    fireEvent.click(screen.getByTestId('chain-validate'));
    expect((await screen.findByTestId('chain-stage-invalid-1')).textContent).toContain(
      'pack_incomplete',
    );
    expect(screen.getByTestId('chain-create')).toHaveProperty('disabled', true);
    expect(posts('/api/v1/chains')).toEqual([]);
  });

  it('one stage cannot be created', async () => {
    addStage({ run_type: 'change' });
    mount();
    fireEvent.change(await screen.findByTestId('chain-name'), { target: { value: 'c' } });
    fireEvent.click(screen.getByTestId('chain-validate'));
    await waitFor(() => expect(posts('/api/v1/runs/validate')).toHaveLength(1));
    expect(screen.getByTestId('chain-create')).toHaveProperty('disabled', true);
  });
});
