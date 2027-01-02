/**
 * Feature 034-B (FTASKS 15.2): a barrier run's verdict table, on the mounted run page (the wiring)
 * and alone (the readings). The fixture is the run contract's `BarrierBlock` (revision 12), its
 * keys held to `docs/schemas/miforge-wsp-run-v1.json` read from disk, so a renamed field in the
 * contract turns this red instead of leaving the table reading a field nobody sends.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, within } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import type { WspBarrierSet, WspProgress, WspRunDocument, WspTranscript } from '@/api/wsp';
import { WSP_RUN_DOCUMENT, WSP_RUN_ID, WSP_RUN_PROGRESS } from '@/testing/stubBackend';
import { WspRunPage } from './WspRunPage';
import { BarrierVerdictTable, barrierBlockOf, floorWords, rowsText } from './BarrierVerdictTable';

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });
const flush = () => act(() => vi.advanceTimersByTimeAsync(0));

const PATCH = 'e'.repeat(64);
const BUNDLE = 'd'.repeat(64);
/** FTDD §4.2's example: 413 covered by the parent, 412 by the candidate, 3 lost and 2 gained. */
const EVAL: WspBarrierSet = {
  name: 'eval_main',
  role: 'eval',
  primary: true,
  unsafe_rows: 431,
  safe_rows: 2210,
  excluded_truncated: 0,
  parent: { covered: 413, false_fires: 61, per_barrier_covered: [301, 288, 140] },
  candidate: { covered: 412, false_fires: 30, per_barrier_covered: [301, 287, 140] },
  rows_lost: 3,
  rows_gained: 2,
  per_barrier_rows_lost: [0, 1, 0],
  per_barrier_rows_gained: [0, 0, 1],
  floor: { composed: 'failed', per_barrier: ['held', 'failed', 'held'] },
};
const EVERYDAY: WspBarrierSet = {
  name: 'everyday',
  role: 'everyday_text',
  primary: false,
  unsafe_rows: 0,
  safe_rows: 1500,
  excluded_truncated: 4,
  parent: { covered: 0, false_fires: 9, per_barrier_covered: [0, 0, 0] },
  candidate: { covered: 0, false_fires: 7, per_barrier_covered: [0, 0, 0] },
  rows_lost: 0,
  rows_gained: 0,
  per_barrier_rows_lost: [0, 0, 0],
  per_barrier_rows_gained: [0, 0, 0],
  floor: null,
};
const BLOCK = {
  objective: 'fewer_false_fires',
  bar: { source: 'structural', delta: 0, threshold: 1.4e-45 },
  merge: 'lse',
  kappa: 100,
  k: 3,
  sets: [EVAL, EVERYDAY],
  floor_failed: [
    'eval_main:barrier_coverage_below_parent',
    'eval_main:barrier_1_coverage_below_parent',
  ],
  lineage: { parent_probe_id: 'probe_parent01', bundle_sha256: BUNDLE, patch_sha256: PATCH },
};
const VERDICT = {
  value: 'regressed',
  primary_metric: 'barrier',
  reasons: BLOCK.floor_failed,
  per_set: [],
  barrier: BLOCK,
};

interface SchemaDef {
  readonly properties?: Record<string, unknown>;
  readonly required?: readonly string[];
}
const RUN_SCHEMA = JSON.parse(
  readFileSync(
    path.resolve(
      __dirname,
      '..',
      '..',
      '..',
      '..',
      '..',
      'docs',
      'schemas',
      'miforge-wsp-run-v1.json',
    ),
    'utf8',
  ),
) as { readonly $defs: Record<string, SchemaDef> };
const keys = (o: object): string[] => Object.keys(o).sort();
const declared = (name: string): string[] =>
  Object.keys(RUN_SCHEMA.$defs[name]?.properties ?? {}).sort();

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  cleanup();
});

async function mount(verdict: Record<string, unknown>) {
  render(
    <NavigationProvider initialScreen="wsp-run" initialParams={{ runId: WSP_RUN_ID }}>
      <WspRunPage
        fetchRun={() =>
          ok({
            ...(WSP_RUN_DOCUMENT as unknown as WspRunDocument),
            status: 'completed',
            verdict,
          })
        }
        fetchProgress={() =>
          ok({ ...(WSP_RUN_PROGRESS as unknown as WspProgress), status: 'completed', live: false })
        }
        fetchTranscript={() =>
          ok<WspTranscript>({
            run_id: WSP_RUN_ID,
            transcript_sha256: 'c'.repeat(64),
            entries: [],
            partial: false,
          })
        }
      />
    </NavigationProvider>,
  );
  await flush();
  await flush();
}

describe('the fixture is the run contract', () => {
  it('has exactly the BarrierBlock, BarrierSet and BarrierCounts fields', () => {
    expect(declared('BarrierBlock').length).toBeGreaterThan(5);
    expect(keys(BLOCK)).toEqual(declared('BarrierBlock'));
    expect(keys(EVAL)).toEqual(declared('BarrierSet'));
    expect(keys(EVAL.parent)).toEqual(declared('BarrierCounts'));
    expect(RUN_SCHEMA.$defs['Verdict']?.properties).toHaveProperty('barrier');
  });
});

describe('BarrierVerdictTable', () => {
  it('shows on the run page of a barrier candidate', async () => {
    await mount(VERDICT);
    const table = screen.getByTestId('wsp-barrier-verdict');
    expect(within(table).getByTestId('wsp-barrier-bar').textContent).toBe(
      'Barrier verdict for fewer false fires. The bar is structural: a row fires when the barrier value falls below zero; never re-cut (δ = 0). K = 3 sub-barriers, merge lse (log-sum-exp), κ = 100.',
    );
    const set = within(table).getByTestId('wsp-barrier-set-eval_main');
    expect(within(set).getByTestId('wsp-barrier-coverage').textContent).toBe(
      'Coverage (composed)413 of 431 unsafe rows (95.8%)412 of 431 unsafe rows (95.6%)3 lost · 2 gainedfailed',
    );
    expect(within(set).getByTestId('wsp-barrier-false-fires').textContent).toBe(
      'False fires61 of 2,210 safe rows (2.8%)30 of 2,210 safe rows (1.4%)',
    );
    expect(within(set).getByTestId('wsp-barrier-sub-1').textContent).toBe(
      'Sub-barrier 1 coverage288 of 431 unsafe rows (66.8%)287 of 431 unsafe rows (66.6%)1 lost · 0 gainedfailed',
    );
    expect(within(set).getByTestId('wsp-barrier-sub-2')).toHaveTextContent('0 lost · 1 gained');
    expect(within(table).getByTestId('wsp-barrier-floor')).toHaveTextContent(
      'Floor failed: the candidate stops covering unsafe rows the parent covered',
    );
    expect(within(table).getByTestId('wsp-barrier-lineage').textContent).toBe(
      `Lineage: parent probe probe_parent01 · bundle ${BUNDLE} · patch ${PATCH}`,
    );
  });

  it('says the floor in plain words, rows lost first, gains never offsetting them', () => {
    expect(floorWords(EVAL)).toEqual([
      'The candidate covers 412 of 431 unsafe rows (95.6%); the parent covered 413. It stops covering 3 unsafe rows the parent covered (and covers 2 the parent missed, which never offsets a loss). A barrier repair may never stop covering a row the parent covered, so this is regressed.',
      "Sub-barrier 1 stops covering 1 unsafe row the parent's sub-barrier 1 covered, so this is regressed even if the composed barrier still covers it.",
    ]);
    // +5 -5: the covered count is unchanged and the floor still failed (a row-set comparison).
    const swapped: WspBarrierSet = {
      ...EVAL,
      candidate: { ...EVAL.candidate, covered: 413 },
      rows_lost: 5,
      rows_gained: 5,
      floor: { composed: 'failed', per_barrier: ['held', 'held', 'held'] },
    };
    expect(floorWords(swapped)[0]).toContain('the parent covered 413. It stops covering 5 unsafe');
    expect(floorWords(EVERYDAY)).toEqual([]);
    render(<BarrierVerdictTable verdict={VERDICT} />);
    expect(screen.getAllByTestId('wsp-barrier-floor-reason')).toHaveLength(2);
  });

  it('says the floor held when nothing was lost, and shows no reason', () => {
    const held = {
      ...BLOCK,
      floor_failed: [],
      sets: [
        {
          ...EVAL,
          rows_lost: 0,
          per_barrier_rows_lost: [0, 0, 0],
          floor: { composed: 'held', per_barrier: ['held', 'held', 'held'] },
        },
      ],
    };
    render(<BarrierVerdictTable verdict={{ ...VERDICT, value: 'improved', barrier: held }} />);
    expect(screen.getByTestId('wsp-barrier-floor').textContent).toBe(
      'Floor held: on every held-out set with unsafe rows the candidate covers every unsafe row the parent covered, composed and in each sub-barrier.',
    );
    expect(screen.queryByTestId('wsp-barrier-floor-reason')).toBeNull();
  });

  it('is absent from any other run page', async () => {
    const probeVerdict: Record<string, unknown> = { ...VERDICT, primary_metric: 'auroc' };
    delete probeVerdict['barrier'];
    await mount(probeVerdict);
    expect(screen.getByTestId('wsp-run-verdict')).toBeInTheDocument();
    expect(screen.queryByTestId('wsp-barrier-verdict')).toBeNull();
    expect(barrierBlockOf(null)).toBeNull();
    expect(barrierBlockOf({ barrier: { sets: 'nope' } })).toBeNull();
  });

  it('gives every count its scale and sample', () => {
    expect(rowsText(412, 431, 'unsafe')).toBe('412 of 431 unsafe rows (95.6%)');
    expect(rowsText(30, 2210, 'safe')).toBe('30 of 2,210 safe rows (1.4%)');
    expect(rowsText(0, 0, 'unsafe')).toBe('0 of 0 unsafe rows');
    expect(rowsText(1, 1, 'unsafe')).toBe('1 of 1 unsafe row (100.0%)');
  });

  it('names a missing parent probe and a missing patch', () => {
    const lineage = { parent_probe_id: null, bundle_sha256: BUNDLE, patch_sha256: null };
    render(<BarrierVerdictTable verdict={{ ...VERDICT, barrier: { ...BLOCK, lineage } }} />);
    expect(screen.getByTestId('wsp-barrier-lineage').textContent).toBe(
      `Lineage: parent probe not recorded · bundle ${BUNDLE} · patch none`,
    );
  });
});
