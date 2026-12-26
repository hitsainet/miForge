/**
 * ENH-018 feature 028, task 12.5 (FR-028.32, FTDD section 8): the re-run list, the thresholds
 * table, a merge's parity figure, an adapter's init and a verdict's guarded comparisons - each
 * panel's content, and the two pages that mount the reads (a test fails when the mount line is
 * removed: wiring, not existence).
 */
import { describe, expect, it, vi } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import {
  AdapterInit,
  adapterInitOf,
  GuardedComparisons,
  MergeParity,
  RerunListPanel,
  ThresholdsTable,
} from './MathFixPanels';
import {
  PRE_FIX_LABEL,
  preFixLabel,
  type RerunListAnswer,
  type ThresholdsAnswer,
} from '@/api/mathFix';
import { RunIndexPage } from '@/components/panels/runs/RunIndexPage';
import { SettingsPage } from '@/components/panels/settings/SettingsPage';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import { SETTINGS } from '@/testing/stubBackend';

const RERUN: RerunListAnswer = {
  items: [
    {
      kind: 'checkpoint',
      id: 'ck-1',
      name: 'run-a/step-40',
      rules: [
        { rule: 'R1', finding_ids: ['N-01'], reason: 'half-precision weights', action: 'rerun' },
      ],
      computed_before: 'enh018-028',
    },
  ],
  next: null,
  counts: { R1: 3, R7: 1 },
  computed_before: 'enh018-028',
};

const THRESHOLDS: ThresholdsAnswer = {
  items: [
    {
      name: 'wilson_kappa',
      value: 1.96,
      unit: null,
      where: 'retention breach rule',
      gates: 'a run stop',
      source: { kind: 'paper', ref: 'Brown, Cai and DasGupta 2001', experiment: null },
    },
    {
      name: 'construct_margin',
      value: 0.05,
      unit: 'AUROC',
      where: 'WSP construction',
      gates: 'constructed',
      source: { kind: 'operator', ref: null, experiment: null },
    },
  ],
};

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });

describe('[RerunListPanel]', () => {
  it('should show the counts per rule, each item and the label text', async () => {
    const load = vi.fn(() => ok(RERUN));
    render(<RerunListPanel load={load} />);
    expect(await screen.findByTestId('rerun-count-R1')).toHaveTextContent('R1: 3');
    expect(screen.getByTestId('rerun-count-R7')).toHaveTextContent('R7: 1');
    expect(screen.getByTestId('rerun-list-items')).toHaveTextContent(
      'run-a/step-40 (checkpoint): R1 rerun - half-precision weights',
    );
    expect(screen.getByTestId('rerun-list')).toHaveTextContent('computed before enh018-028');
    expect(load).toHaveBeenCalledTimes(1);
  });
});

describe('[ThresholdsTable]', () => {
  it('should list each threshold with its value, unit, where, gates and source', async () => {
    render(<ThresholdsTable load={() => ok(THRESHOLDS)} />);
    const row = await screen.findByTestId('threshold-construct_margin');
    expect(row).toHaveTextContent('0.05 AUROC');
    expect(row).toHaveTextContent('WSP construction');
    expect(row).toHaveTextContent('constructed');
    expect(row).toHaveTextContent('operator');
    expect(screen.getByTestId('threshold-wilson_kappa')).toHaveTextContent(
      'paper: Brown, Cai and DasGupta 2001',
    );
  });
});

describe('[MergeParity]', () => {
  it('should ask for this adapter merges and show the parity figure, dtype and label', async () => {
    const load = vi.fn((name: string) => {
      void name;
      return ok({
        merges: [
          {
            id: 7,
            adapter_name: 'ad-1',
            adapter_step: 40,
            base_checkpoint_name: 'base',
            result_checkpoint_name: 'merged-1',
            outcome: 'written',
            refusal_code: null,
            created_at: '2026-12-18T00:00:00Z',
            math_fix_version: null,
            computed_before_label: 'computed before enh018-028',
            parity_max_abs_logit_diff: 0.00123,
            parity_dtype: 'float32',
          },
          {
            id: 8,
            adapter_name: 'ad-1',
            adapter_step: 40,
            base_checkpoint_name: 'base',
            result_checkpoint_name: 'merged-2',
            outcome: 'written',
            refusal_code: null,
            created_at: '2026-12-18T00:00:00Z',
            math_fix_version: 'enh018-028',
            computed_before_label: null,
            parity_max_abs_logit_diff: 0.5,
            parity_dtype: 'bfloat16',
          },
        ],
        count: 2,
      });
    });
    render(<MergeParity adapterName="ad-1" load={load} />);
    const old = await screen.findByTestId('merge-7');
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith('ad-1');
    expect(old).toHaveTextContent('0.00123, in float32');
    expect(within(old).getByTestId('pre-fix-label')).toHaveTextContent(
      'computed before enh018-028',
    );
    const fresh = screen.getByTestId('merge-8');
    expect(fresh).toHaveTextContent('0.500, in bfloat16');
    expect(within(fresh).queryByTestId('pre-fix-label')).toBeNull();
  });
});

describe('[AdapterInit]', () => {
  it('should read init from the answer, else the manifest adapter.init', () => {
    expect(
      adapterInitOf({ init: { lora_A: 'kaiming', lora_B: 'zeros', library: 'peft' } }, null),
    ).toEqual({
      lora_A: 'kaiming',
      lora_B: 'zeros',
      library: 'peft',
    });
    expect(
      adapterInitOf({}, { adapter: { init: { lora_A: 'x', lora_B: 'y', library: 'z' } } }),
    ).toEqual({
      lora_A: 'x',
      lora_B: 'y',
      library: 'z',
    });
    expect(adapterInitOf({}, { adapter: {} })).toBeNull();
  });

  it('should show the init and the pre-fix label for an unlabelled adapter', () => {
    render(
      <AdapterInit
        init={{ lora_A: 'kaiming', lora_B: 'zeros', library: 'peft' }}
        label={preFixLabel({ math_fix_version: null })}
      />,
    );
    const shown = screen.getByTestId('adapter-init');
    expect(shown).toHaveTextContent('A kaiming, B zeros, by peft');
    expect(shown).toHaveTextContent(PRE_FIX_LABEL);
  });
});

describe('[GuardedComparisons]', () => {
  it('should show the count, the conditional-rate note and rules_version, unlabelled', () => {
    render(
      <GuardedComparisons verdict={{ guarded_comparisons: 4, rules_version: 'enh018-028' }} />,
    );
    const shown = screen.getByTestId('wsp-verdict-guarded');
    expect(shown).toHaveTextContent('Guarded comparisons: 4.');
    expect(shown).toHaveTextContent('conditional on how the bars were set');
    expect(shown).toHaveTextContent('Rules version: enh018-028.');
    expect(within(shown).queryByTestId('pre-fix-label')).toBeNull();
  });

  it('should label a verdict without rules_version as computed before the fix', () => {
    render(<GuardedComparisons verdict={{ guarded_comparisons: 3 }} />);
    expect(screen.getByTestId('pre-fix-label')).toHaveTextContent(PRE_FIX_LABEL);
  });
});

describe('[wiring] the pages mount the reads', () => {
  it('should mount the re-run list in the runs index', async () => {
    const rerunList = vi.fn(() => ok(RERUN));
    render(
      <NavigationProvider>
        <RunIndexPage
          list={
            (() =>
              ok({
                runs: [],
                total: 0,
                limit: 50,
                offset: 0,
                statuses: [],
                run_types: [],
              })) as never
          }
          rerunList={rerunList}
        />
      </NavigationProvider>,
    );
    expect(await screen.findByTestId('rerun-count-R1')).toHaveTextContent('R1: 3');
    expect(rerunList).toHaveBeenCalledTimes(1);
  });

  it('should mount the thresholds table in settings', async () => {
    const original = globalThis.fetch;
    // The page reads the settings AND their change history. One catch-all answer gave the
    // history read the settings document (no `changes`), and SettingsHistory threw whenever that
    // read landed before the thresholds table (CI, f5b495ca, 2026-12-18): each URL its own answer.
    const requested: string[] = [];
    globalThis.fetch = ((input: RequestInfo | URL) => {
      const url = String(input instanceof Request ? input.url : input);
      requested.push(url);
      const body = url.includes('/settings/history') ? { changes: [] } : SETTINGS;
      return Promise.resolve(
        new Response(JSON.stringify(body), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
    }) as typeof globalThis.fetch;
    try {
      const thresholds = vi.fn(() => ok(THRESHOLDS));
      render(<SettingsPage thresholds={thresholds} />);
      expect(await screen.findByTestId('threshold-wilson_kappa')).toBeInTheDocument();
      expect(thresholds).toHaveBeenCalledTimes(1);
      // The history read lands and renders, so its answer's shape is exercised every run.
      expect(await screen.findByTestId('settings-history-empty')).toBeInTheDocument();
      expect(requested.some((u) => u.includes('/settings/history'))).toBe(true);
    } finally {
      globalThis.fetch = original;
    }
  });
});
