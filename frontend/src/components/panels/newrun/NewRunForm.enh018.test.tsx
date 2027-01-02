/**
 * ENH-018 feature 028, task 12.5 (FR-028.32, FTDD section 8): the new-run form's preference and
 * reward terms, weight decay, the fixed gradient accumulation, the retention breach rule, and
 * the stop-condition metric help. Asserted on the **body the form posts** and how many times.
 *
 * Negative control (FR-028.32 NC): drop `dpo` from `buildBody` and the first test goes red.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { NewRunForm } from './NewRunForm';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import { choose } from '@/components/common/pickerTestKit';

const source = (name: string, partKind: string) => ({
  name,
  part_kind: partKind,
  objective: name === 'reward' ? 'grpo' : 'dpo',
  requires: { part_kind: partKind, selector: false, grader: false, generation_provider: false },
  available: true,
  unavailable_reason: null,
  summary: name,
});

const LISTS: Readonly<Record<string, unknown>> = {
  '/api/v1/run-types': {
    run_types: [{ name: 'change', stored_as: 'change', changes: 'everything' }],
    count: 1,
  },
  '/api/v1/packs': { packs: [] },
  '/api/v1/selectors': [],
  '/api/v1/models/sources': { modes: [], default: 'load' },
  '/api/v1/signal-sources': {
    sources: [source('preference-pairs', 'preference_pairs'), source('reward', 'prompt_set')],
    count: 2,
    available: 2,
  },
  '/api/v1/stop-conditions': {
    conditions: [
      {
        condition: 'loss_plateau',
        configured: true,
        required_parameters: ['metric'],
        precedence_rank: 1,
        summary: 'the loss stops improving',
        metrics: ['raw', 'window_mean', 'slope_upper_bound'],
        metric_help: {
          raw: 'raw help',
          window_mean: 'mean help',
          slope_upper_bound: 'fires only when even the upper bound of the slope shows no gain',
        },
      },
    ],
    count: 1,
    closed: true,
    precedence: ['loss_plateau'],
    minimum_enabled: 1,
  },
};

let originalFetch: typeof globalThis.fetch;
beforeEach(() => {
  originalFetch = globalThis.fetch;
  globalThis.fetch = ((input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input.toString();
    const path = url.split('?')[0] ?? url;
    return Promise.resolve(
      new Response(JSON.stringify(LISTS[path] ?? {}), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  }) as typeof globalThis.fetch;
});
afterEach(() => {
  globalThis.fetch = originalFetch;
});

type Accepted = ApiResult<{ readonly run_id: string }>;
const accepted: Accepted = { ok: true, value: { run_id: 'run-new' } };

function mount(submit: (body: unknown) => Promise<Accepted>) {
  return render(
    <NavigationProvider initialScreen="new-run">
      <NewRunForm submit={submit as never} />
    </NavigationProvider>,
  );
}

describe('[NewRunForm ENH-018 terms]', () => {
  it('should post signal_source.dpo for a preference-pairs source, and weight decay', async () => {
    const submit = vi.fn(() => Promise.resolve(accepted));
    mount(submit);
    await choose('signal-source-select', 'preference-pairs');
    expect(await screen.findByTestId('preference-terms')).toHaveTextContent('Preference');
    expect(screen.queryByTestId('reward-terms')).toBeNull();
    await userEvent.type(screen.getByTestId('dpo-beta'), '0.1');
    await userEvent.selectOptions(screen.getByTestId('dpo-reference'), 'frozen_copy');
    await userEvent.type(screen.getByTestId('optimizer-weightDecay'), '0.01');
    await userEvent.selectOptions(screen.getByTestId('retention-breach-rule'), 'upper_below_floor');
    await userEvent.click(screen.getByTestId('start-run'));
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
    expect(submit).toHaveBeenCalledWith({
      run_configuration: { weight_decay: 0.01 },
      signal_source: {
        source: 'preference-pairs',
        dpo: { beta: 0.1, reference: 'frozen_copy' },
      },
      scoring: { retention_breach_rule: 'upper_below_floor' },
    });
  });

  it('should post signal_source.grpo with a frozen-copy reference above 0, and the temperature', async () => {
    const submit = vi.fn(() => Promise.resolve(accepted));
    mount(submit);
    await choose('signal-source-select', 'reward');
    expect(await screen.findByTestId('reward-terms')).toHaveTextContent(
      'Use 1 for an on-policy sample',
    );
    expect(screen.queryByTestId('grpo-reference')).toBeNull();
    await userEvent.type(screen.getByTestId('grpo-kl'), '0.05');
    expect(screen.getByTestId('grpo-reference')).toHaveTextContent('frozen copy');
    await userEvent.type(screen.getByTestId('grpo-temperature'), '1');
    await userEvent.click(screen.getByTestId('start-run'));
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
    expect(submit).toHaveBeenCalledWith({
      signal_source: {
        source: 'reward',
        grpo: { kl_coefficient: 0.05, reference: 'frozen_copy' },
        params: { temperature: 1 },
      },
    });
  });

  it('should not carry preference terms into a reward source after a switch', async () => {
    const submit = vi.fn(() => Promise.resolve(accepted));
    mount(submit);
    await choose('signal-source-select', 'preference-pairs');
    await userEvent.type(await screen.findByTestId('dpo-beta'), '0.1');
    await choose('signal-source-select', 'reward');
    await userEvent.click(screen.getByTestId('start-run'));
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
    expect(submit).toHaveBeenCalledWith({ signal_source: { source: 'reward' } });
  });

  it('should show gradient accumulation fixed at 1 with its reason, and offer no input', async () => {
    mount(vi.fn(() => Promise.resolve(accepted)));
    expect(await screen.findByTestId('gradient-accumulation-fixed')).toHaveTextContent(
      /Gradient accumulation: 1, fixed\. Every step takes exactly one batch/,
    );
    expect(screen.queryByTestId('optimizer-gradientAccumulation')).toBeNull();
  });

  it('should show the slope_upper_bound help once that metric is chosen', async () => {
    mount(vi.fn(() => Promise.resolve(accepted)));
    await userEvent.click(screen.getByRole('button', { name: /Add a stop condition/ }));
    await choose('stop-condition-0', 'loss_plateau');
    await choose('stop-param-0-metric', 'slope_upper_bound');
    expect(screen.getByTestId('stop-metric-help-0')).toHaveTextContent(
      'slope_upper_bound: fires only when even the upper bound of the slope shows no gain',
    );
  });
});
