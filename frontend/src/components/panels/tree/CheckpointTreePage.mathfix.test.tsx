/**
 * Review 028-2 (F1, F2 survived): opening an ADAPTER row mounts its initialisation and its merges'
 * parity figure inside the open manifest. Stubbed at `fetch`, the HTTP boundary.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import { CheckpointTreePage } from './CheckpointTreePage';

const ADAPTER = 'run-a/adapter-step-10';

const adapterNode = {
  name: ADAPTER,
  kind: 'adapter',
  run_id: 'run-a',
  step: 10,
  domain: 'notary',
  domain_state: 'recorded',
  parent: null,
  base: { target: null, state: 'root' },
  merged: null,
  merged_verification: null,
  test: null,
  manifest_sha256: '0'.repeat(64),
  path: '/data/run-a/adapter-step-10',
  run_indexed: true,
};

let calls: string[] = [];

beforeEach(() => {
  calls = [];
  vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
    const url = new URL(String(input), 'http://local');
    calls.push(`${url.pathname}${url.search}`);
    const respond = (body: unknown): Promise<Response> =>
      Promise.resolve(
        new Response(JSON.stringify(body), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
    if (url.pathname === '/api/v1/tree') {
      return respond({
        nodes: [adapterNode],
        edges: [],
        page: { limit: 2000, offset: 0, total: 1 },
        index_stale: [],
      });
    }
    if (url.pathname === `/api/v1/adapters/${ADAPTER}`) {
      return respond({
        name: ADAPTER,
        math_fix_version: 'enh018-028',
        init: { lora_A: 'kaiming_uniform', lora_B: 'zeros', library: 'peft 0.21.2' },
        manifest: { kind: 'adapter', adapter: {} },
      });
    }
    if (url.pathname === '/api/v1/merges') {
      return respond({
        merges: [
          {
            id: 7,
            outcome: 'merged',
            result_checkpoint_name: 'run-a/merged',
            parity_max_abs_logit_diff: 0.0123,
            parity_dtype: 'bfloat16',
            math_fix_version: 'enh018-028',
          },
        ],
        count: 1,
      });
    }
    return Promise.resolve(new Response('{}', { status: 404 }));
  });
});

afterEach(() => vi.unstubAllGlobals());

async function settle(): Promise<void> {
  for (let index = 0; index < 6; index += 1) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }
}

describe('[CheckpointTreePage] adapter row (ENH-018 028)', () => {
  it('should mount the adapter init and the merge parity figure in the open manifest', async () => {
    render(
      <NavigationProvider initialScreen="checkpoints" initialParams={{}}>
        <CheckpointTreePage />
      </NavigationProvider>,
    );
    await settle();
    fireEvent.click(screen.getByTestId(`manifest-toggle-${ADAPTER}`));
    await settle();
    const panel = screen.getByTestId('tree-manifest');
    expect(within(panel).getByTestId('adapter-init')).toHaveTextContent(
      'A kaiming_uniform, B zeros, by peft 0.21.2',
    );
    const merge = within(within(panel).getByTestId('merge-parity')).getByTestId('merge-7');
    expect(merge).toHaveTextContent('0.0123');
    expect(merge).toHaveTextContent('bfloat16');
    expect(calls.filter((c) => c.startsWith('/api/v1/merges'))).toEqual([
      `/api/v1/merges?adapter_name=${encodeURIComponent(ADAPTER)}`,
    ]);
  });
});
