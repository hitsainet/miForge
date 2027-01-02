/**
 * Feature 025 (FTASKS 5.2): a J-Lens run's verdict table and re-gate list, on the mounted run page
 * (the wiring) and alone (the readings).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, screen, within } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import type { WspProgress, WspRunDocument, WspTranscript } from '@/api/wsp';
import { WSP_RUN_DOCUMENT, WSP_RUN_ID, WSP_RUN_PROGRESS } from '@/testing/stubBackend';
import { WspRunPage } from './WspRunPage';
import { LensVerdictTable, againstLabel, reading } from './LensVerdictTable';

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });
const flush = () => act(() => vi.advanceTimersByTimeAsync(0));

const d = (against: string, lower: number, upper: number, metric = 'kl_mean') => ({
  metric,
  against,
  estimate: (lower + upper) / 2,
  lower,
  upper,
  worse_if: metric === 'kl_mean' ? 'higher' : 'lower',
});
const VERDICT = {
  value: 'not_significant',
  reasons: ['eval:kl_not_below_baseline:logit_lens'],
  per_set: [
    {
      name: 'eval',
      role: 'primary',
      primary: true,
      deltas: [
        d('parent', -0.4, -0.2),
        d('control', -0.3, -0.1),
        d('baseline:logit_lens', -0.05, 0.02),
        d('parent', -0.01, 0.01, 'top1_agreement'),
      ],
    },
  ],
};
const REGATE = {
  bit_identical_layers: [2],
  edited_layers: [5],
  target_weights_identity: null,
  full_gate_required: true,
};

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  cleanup();
});

async function mount(regate: typeof REGATE | undefined) {
  render(
    <NavigationProvider initialScreen="wsp-run" initialParams={{ runId: WSP_RUN_ID }}>
      <WspRunPage
        fetchRun={() =>
          ok({
            ...(WSP_RUN_DOCUMENT as unknown as WspRunDocument),
            status: 'completed',
            verdict: VERDICT,
            ...(regate === undefined ? {} : { regate }),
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

describe('LensVerdictTable', () => {
  it('shows on the run page of a J-Lens candidate, with its re-gate list', async () => {
    await mount(REGATE);
    const table = screen.getByTestId('wsp-lens-verdict');
    const rows = within(table).getAllByTestId('wsp-lens-verdict-row');
    expect(rows).toHaveLength(4);
    expect(rows[1]).toHaveTextContent('random edit (control)');
    expect(rows[1]).toHaveTextContent('better');
    expect(rows[2]).toHaveTextContent('logit lens');
    expect(rows[2]).toHaveTextContent('not significant');
    const regate = screen.getByTestId('wsp-lens-regate');
    expect(regate).toHaveTextContent('Layers left bit-identical: 2');
    expect(regate).toHaveTextContent('layers edited: 5');
    expect(regate).toHaveTextContent('Full gate required');
  });

  it('is absent from any other run page', async () => {
    await mount(undefined);
    expect(screen.getByTestId('wsp-run-verdict')).toBeInTheDocument();
    expect(screen.queryByTestId('wsp-lens-verdict')).toBeNull();
  });

  it('reads each interval in its metric direction', () => {
    expect(reading(d('parent', -0.4, -0.2))).toBe('better');
    expect(reading(d('parent', 0.1, 0.2))).toBe('worse');
    expect(reading(d('parent', 0.01, 0.02, 'top1_agreement'))).toBe('better');
    expect(reading(d('parent', -0.02, -0.01, 'top1_agreement'))).toBe('worse');
    expect(againstLabel('baseline:refit')).toBe('refit lens');
    expect(againstLabel('baseline:threshold_recut')).toBe('threshold recut');
  });

  it('says a partial gate when the identity holds', () => {
    render(<LensVerdictTable verdict={null} regate={{ ...REGATE, full_gate_required: false }} />);
    expect(screen.getByTestId('wsp-lens-regate')).toHaveTextContent('Partial gate');
  });
});

describe('the fidelity block (FTASKS 4.4, run-contract revision 9)', () => {
  const FIDELITY_VERDICT = {
    value: 'improved',
    primary_metric: 'fidelity',
    per_set: [],
    fidelity: {
      layers: [2, 5],
      per_set: [
        {
          name: 'eval',
          role: 'eval',
          primary: true,
          checks: {
            candidate: { '2': { structural: 'pass', envelope: 'pass' } },
            parent: { '2': { structural: 'pass', envelope: 'fail' } },
          },
          failing_checks: { candidate: 0, parent: 1 },
          diagnostics: [{ ...d('parent', -0.4, -0.2, 'kl_to_model_mean'), worse_if: 'higher' }],
        },
      ],
    },
  };

  it('shows each head’s failing checks and per-layer statuses, then the diagnostics', () => {
    render(<LensVerdictTable verdict={FIDELITY_VERDICT} regate={REGATE} />);
    const block = screen.getByTestId('wsp-lens-fidelity-eval');
    const rows = within(block).getAllByTestId('wsp-lens-check-row');
    expect(rows.map((r) => r.textContent)).toEqual([
      'candidate0layer 2: pass / pass',
      'parent1layer 2: pass / fail',
    ]);
    expect(within(block).getByText(/these decide the verdict/)).toBeTruthy();
    const diag = screen.getByTestId('wsp-lens-diagnostics-eval');
    expect(diag.textContent).toContain('never deciding');
    expect(diag.textContent).toContain('kl to model mean');
  });

  it('renders no fidelity block for a verdict without one', () => {
    render(<LensVerdictTable verdict={VERDICT} regate={REGATE} />);
    expect(screen.queryByTestId('wsp-lens-fidelity-eval')).toBeNull();
  });
});
