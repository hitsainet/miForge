/**
 * Start a WSP run from the screen (ENH-014 PW4; FR-PW4-17, -18), through the mounted WSP runs page
 * with `fetch` stubbed under the real `api/client.ts`: Validate sends the form's body; an edit
 * after it disables Start; Start sends exactly the validated body; the built-in bundle is offered
 * for inspect only; Start from this run prefills the form field by field.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import { choose, pickerValues } from '@/components/common/pickerTestKit';
import { WspRunsPage } from './WspRunsPage';
import { DRAFT_PREFIX } from '@/stores/draftStorage';
import { EMPTY_START, decodeStartDraft, draftFromRequest, startBody } from './WspStartForm';

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });
const SHA = 'a'.repeat(64);
const BUILTIN = 'f'.repeat(64);

const BUNDLES = {
  bundles: [
    {
      bundle_sha256: SHA,
      owner: 'miworkbench',
      bundle_id: 'wsb_probe1',
      bundle_kind: 'linear_probe',
      model: 'm',
      layer: 12,
      sensitivity: 'not_sensitive',
      import_status: 'imported',
    },
    {
      bundle_sha256: BUILTIN,
      owner: 'miforge',
      bundle_id: 'wsb_miforgeprotocoltest1',
      bundle_kind: 'linear_probe',
      model: 'fixture',
      layer: 0,
      sensitivity: 'not_sensitive',
      import_status: 'imported',
    },
  ],
};
const ENDPOINTS = {
  endpoints: [
    {
      id: 'ep-local',
      kind: 'openai_compatible',
      base_url: 'http://x',
      model: 'qwen',
      locality: 'local',
      serving: 'miserver',
      output_cap_field: 'max_tokens',
    },
  ],
};
const VALIDATION = {
  request: {},
  request_sha256: '5'.repeat(64),
  approval_action: 'wsp_session',
  locality: 'local',
  sensitivity: { value: 'not_sensitive', effective: 'not_sensitive' },
  budgets: { max_steps: 6 },
  caller_ref: null,
};

let sent: { method: string; path: string; body: unknown }[];
let validation: Record<string, unknown>;
let originalFetch: typeof globalThis.fetch;

beforeEach(() => {
  sent = [];
  validation = VALIDATION;
  originalFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    const body = init?.body === undefined ? undefined : JSON.parse(String(init.body));
    sent.push({ method, path: url.pathname, body });
    const reply = (value: unknown) =>
      new Response(JSON.stringify(value), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    if (url.pathname === '/api/v1/wsp/bundles') return reply(BUNDLES);
    if (url.pathname === '/api/v1/wsp/endpoints') return reply(ENDPOINTS);
    if (url.pathname === `/api/v1/wsp/bundles/${SHA}`)
      return reply({
        ...BUNDLES.bundles[0],
        manifest: { heldout_ref: { sets: [{ name: 'eval' }, { name: 'eval2' }] } },
      });
    if (url.pathname === '/api/v1/wsp/runs/validate') return reply(validation);
    if (url.pathname === '/api/v1/wsp/runs' && method === 'POST')
      return reply({
        run_id: 'wsp_new000000001',
        request_sha256: '5'.repeat(64),
        status: 'queued',
      });
    if (url.pathname === '/api/v1/wsp/runs/wsp_src00000001')
      return reply({
        run_id: 'wsp_src00000001',
        status: 'completed',
        request: SOURCE_REQUEST,
        lineage: { chain: [] },
      });
    return reply({});
  }) as typeof fetch;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
});

const SOURCE_REQUEST = {
  bundle: { owner: 'miworkbench', bundle_id: 'wsb_probe1', bundle_sha256: SHA },
  kind: 'repair',
  mode: 'program',
  task: 'Fewer false alarms.',
  objective: 'Cut false alarms.',
  scope: { tensors: ['weight'], metrics: ['auroc'] },
  endpoint: { id: 'ep-local', locality: 'local', model: 'qwen' },
  primary_sets: ['eval'],
  budgets: { max_steps: 6, tokens: 20000 },
  caller_ref: 'from-run',
};

function mount(params: Record<string, string> = {}) {
  render(
    <NavigationProvider initialScreen="wsp-runs" initialParams={params}>
      <WspRunsPage list={() => ok({ runs: [] })} readPool={() => ok(null as never)} />
    </NavigationProvider>,
  );
}

const posts = (path: string) => sent.filter((s) => s.method === 'POST' && s.path === path);

describe('the WSP start form', () => {
  // 2026-12-18 (MCP gap (b) and E7 K1, UI parity): Validate shows the answer's warnings and a
  // program create's zeroed start, as forge_wsp_validate_run returns them.
  it("shows Validate's warnings and a zeroed start", async () => {
    validation = {
      ...VALIDATION,
      request: { kind: 'create', mode: 'program', start: 'zeroed' },
      warnings: [{ code: 'editor_may_not_be_resident', message: 'Load the model first.' }],
    };
    mount();
    fireEvent.click(await screen.findByTestId('wsp-start-open'));
    fireEvent.click(await screen.findByTestId('wsp-start-validate'));
    expect((await screen.findByTestId('wsp-start-warning')).textContent).toBe(
      'editor_may_not_be_resident: Load the model first.',
    );
    expect(screen.getByTestId('wsp-start-zeroed')).toBeTruthy();
  });

  it('validates the form body, then starts exactly the validated body', async () => {
    mount();
    fireEvent.click(await screen.findByTestId('wsp-start-open'));
    await waitFor(() => expect(sent.some((s) => s.path === '/api/v1/wsp/endpoints')).toBe(true));
    await waitFor(async () => expect(await pickerValues('wsp-start-bundle')).toEqual([SHA]));
    await choose('wsp-start-bundle', SHA);
    await waitFor(async () =>
      expect(await pickerValues('wsp-start-endpoint')).toEqual(['ep-local']),
    );
    await choose('wsp-start-endpoint', 'ep-local');
    fireEvent.change(screen.getByTestId('wsp-start-task'), {
      target: { value: 'Fewer false alarms.' },
    });
    fireEvent.change(screen.getByTestId('wsp-start-objective'), {
      target: { value: 'Cut false alarms on everyday text.' },
    });
    fireEvent.click(await screen.findByLabelText('eval'));
    expect(screen.getByTestId('wsp-start-submit')).toHaveProperty('disabled', true);
    fireEvent.click(screen.getByTestId('wsp-start-validate'));
    await screen.findByTestId('wsp-start-validated');
    const validated = posts('/api/v1/wsp/runs/validate');
    expect(validated).toHaveLength(1);
    expect(validated[0]!.body).toEqual({
      bundle: { owner: 'miworkbench', bundle_id: 'wsb_probe1', bundle_sha256: SHA },
      kind: 'repair',
      mode: 'session',
      task: 'Fewer false alarms.',
      objective: 'Cut false alarms on everyday text.',
      endpoint_id: 'ep-local',
      sensitivity: 'not_sensitive',
      primary_sets: ['eval'],
    });
    // An edit after Validate disables Start until the next Validate.
    fireEvent.change(screen.getByTestId('wsp-start-task'), { target: { value: 'changed' } });
    expect(screen.getByTestId('wsp-start-submit')).toHaveProperty('disabled', true);
    fireEvent.click(screen.getByTestId('wsp-start-validate'));
    await waitFor(() => expect(posts('/api/v1/wsp/runs/validate')).toHaveLength(2));
    await waitFor(() =>
      expect(screen.getByTestId('wsp-start-submit')).toHaveProperty('disabled', false),
    );
    fireEvent.click(screen.getByTestId('wsp-start-submit'));
    await waitFor(() => expect(posts('/api/v1/wsp/runs')).toHaveLength(1));
    expect(JSON.stringify(posts('/api/v1/wsp/runs')[0]!.body)).toBe(
      JSON.stringify(posts('/api/v1/wsp/runs/validate')[1]!.body),
    );
  });

  // Review 025 R1 finding 5: an unparsable target identity blocks Validate and Start.
  it('disables Validate and Start while the target identity does not parse', async () => {
    const probe = BUNDLES.bundles[0]!;
    probe.bundle_kind = 'jlens_layers';
    try {
      mount();
      fireEvent.click(await screen.findByTestId('wsp-start-open'));
      await waitFor(async () => expect(await pickerValues('wsp-start-bundle')).toContain(SHA));
      await choose('wsp-start-bundle', SHA);
      await waitFor(async () =>
        expect(await pickerValues('wsp-start-endpoint')).toEqual(['ep-local']),
      );
      await choose('wsp-start-endpoint', 'ep-local');
      fireEvent.change(screen.getByTestId('wsp-start-task'), { target: { value: 'Fix layer 2.' } });
      fireEvent.click(await screen.findByLabelText('eval'));
      fireEvent.click(screen.getByTestId('wsp-start-validate'));
      await waitFor(() =>
        expect(screen.getByTestId('wsp-start-submit')).toHaveProperty('disabled', false),
      );
      const field = await screen.findByTestId('wsp-start-target-identity');
      fireEvent.change(field, { target: { value: '{not json' } });
      expect(screen.getByTestId('wsp-start-target-identity-problem')).toBeTruthy();
      expect(screen.getByTestId('wsp-start-validate')).toHaveProperty('disabled', true);
      expect(screen.getByTestId('wsp-start-submit')).toHaveProperty('disabled', true);
      fireEvent.change(field, { target: { value: '' } });
      expect(screen.getByTestId('wsp-start-validate')).toHaveProperty('disabled', false);
    } finally {
      probe.bundle_kind = 'linear_probe';
    }
  });

  // PW4-DEBT-1, closed by the train PW4 review: the form's entries are kept in this browser like
  // every other screen's (task 13.0's rule); the derived persistence test walks the collapsed
  // form only, so these pin it.
  it('keeps an unfinished draft across a reload, and opens the form on it', async () => {
    mount();
    fireEvent.click(await screen.findByTestId('wsp-start-open'));
    fireEvent.change(await screen.findByTestId('wsp-start-task'), {
      target: { value: 'Kept across a reload.' },
    });
    fireEvent.change(screen.getByTestId('wsp-start-kind'), { target: { value: 'inspect' } });
    cleanup();
    mount();
    expect(((await screen.findByTestId('wsp-start-task')) as HTMLInputElement).value).toBe(
      'Kept across a reload.',
    );
    expect((screen.getByTestId('wsp-start-kind') as HTMLSelectElement).value).toBe('inspect');
  });

  it('drops the kept draft once a run starts, and keeps none it cannot read', async () => {
    window.localStorage.setItem(
      `${DRAFT_PREFIX}wsp.start`,
      JSON.stringify({ v: 1, savedAt: 1, data: { task: 7 } }),
    );
    mount();
    expect(await screen.findByTestId('wsp-start-open')).toBeTruthy();
    expect(decodeStartDraft({ ...EMPTY_START, budgets: { other: '1' } })).toBeNull();
    expect(decodeStartDraft(EMPTY_START)).toEqual(EMPTY_START);
    cleanup();
    mount({ from: 'wsp_src00000001' });
    await waitFor(() =>
      expect((screen.getByTestId('wsp-start-task') as HTMLInputElement).value).toBe(
        'Fewer false alarms.',
      ),
    );
    await waitFor(async () => expect(await pickerValues('wsp-start-bundle')).toEqual([SHA]));
    fireEvent.click(screen.getByTestId('wsp-start-validate'));
    await screen.findByTestId('wsp-start-validated');
    await waitFor(() =>
      expect(screen.getByTestId('wsp-start-submit')).toHaveProperty('disabled', false),
    );
    expect(window.localStorage.getItem(`${DRAFT_PREFIX}wsp.start`)).not.toBeNull();
    fireEvent.click(screen.getByTestId('wsp-start-submit'));
    await waitFor(() => expect(posts('/api/v1/wsp/runs')).toHaveLength(1));
    await waitFor(() => expect(window.localStorage.getItem(`${DRAFT_PREFIX}wsp.start`)).toBeNull());
  });

  it('offers the built-in bundle for inspect only', async () => {
    mount();
    fireEvent.click(await screen.findByTestId('wsp-start-open'));
    await waitFor(async () => expect(await pickerValues('wsp-start-bundle')).toEqual([SHA]));
    fireEvent.change(screen.getByTestId('wsp-start-kind'), { target: { value: 'inspect' } });
    expect(await pickerValues('wsp-start-bundle')).toEqual([SHA, BUILTIN]);
  });

  it('Start from this run prefills the form from the run’s frozen request, field by field', async () => {
    mount({ from: 'wsp_src00000001' });
    await waitFor(() =>
      expect((screen.getByTestId('wsp-start-task') as HTMLTextAreaElement).value).toBe(
        'Fewer false alarms.',
      ),
    );
    expect((screen.getByTestId('wsp-start-kind') as HTMLSelectElement).value).toBe('repair');
    expect((screen.getByTestId('wsp-start-mode') as HTMLSelectElement).value).toBe('program');
    expect((screen.getByTestId('wsp-start-budget-max_steps') as HTMLInputElement).value).toBe('6');
    expect((screen.getByTestId('wsp-start-caller-ref') as HTMLInputElement).value).toBe('from-run');
    const draft = draftFromRequest(SOURCE_REQUEST);
    const body = startBody(draft, BUNDLES.bundles[0]);
    expect(body).toEqual({
      bundle: SOURCE_REQUEST.bundle,
      kind: 'repair',
      mode: 'program',
      task: SOURCE_REQUEST.task,
      objective: SOURCE_REQUEST.objective,
      scope: SOURCE_REQUEST.scope,
      endpoint_id: 'ep-local',
      sensitivity: 'not_sensitive',
      primary_sets: ['eval'],
      budgets: { max_steps: 6, tokens: 20000 },
      caller_ref: 'from-run',
    });
  });
});
