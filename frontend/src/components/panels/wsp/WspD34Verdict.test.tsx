/**
 * 016 31.8 (FR-016.52 to .58): the run page's verdict lines for retention, the sensitivity grid,
 * eta_twin ("reported, not gating"), guards with their origin, edit size, and the kept candidate
 * beside the editor's pick.
 */
import { describe, expect, it } from 'vitest';

import type { WspA2 } from '../../../api/wsp';
import { a2Lines, d34Lines } from './WspRunPage';

const verdict = {
  value: 'improved',
  min_gain_pp: 0.5,
  retention: { l_ret_pp: 1.25, component: 'eval/s0', tau_ret_pp: 2, components: [] },
  sensitivity_grid: {
    cells: [
      { min_gain_pp: 0, tau_ret_pp: 1, value: 'improved' },
      { min_gain_pp: 1, tau_ret_pp: 1, value: 'mixed' },
    ],
  },
  twin: { gating: false, eta: { eval: 0.91 } },
  guards: {
    origin: 'frozen',
    evaluated: [{ metric: 'auroc', set: 'eval', from: 'wspc_a', status: 'held' }],
  },
  control_figures: { candidate: { relative_l2: 0.01234, class: 'output' } },
};

describe('d34Lines', () => {
  it('shows each D34 figure the verdict carries', () => {
    expect(d34Lines(verdict)).toEqual([
      'Retention: worst loss 1.25 pp at eval/s0 (τ_ret 2.00 pp)',
      'Sensitivity grid: 1 of 2 cells agree with the verdict (min_gain 0.50 pp)',
      'η_twin: eval 0.91 (reported, not gating)',
      'Guards (frozen): auroc:eval from wspc_a (held)',
      'Edit size: relative L2 0.0123, class output',
    ]);
  });

  it('says gating when the setting is on, and nothing for a verdict before 31.x', () => {
    expect(d34Lines({ twin: { gating: true, eta: {} } })).toEqual(['η_twin: — (gating)']);
    expect(d34Lines({ value: 'improved' })).toEqual([]);
  });
});

describe('a2Lines kept candidate', () => {
  const a2 = {
    evaluations_used: 1,
    evaluations_budget: 4,
    candidates: 2,
    editor_pick: 2,
    kept: 1,
    never_evaluated: [],
    abstained: false,
    transcript_chained: true,
    limits: { cell_time_s: 60, tool_chars: 6000, malformed_retries: 2 },
    fitting: { mode: null, solves: 0, refused: 0, scan: { sources: 0, flagged: [] } },
  } as unknown as WspA2;
  it('puts miForge kept candidate beside the editor pick', () => {
    expect(a2Lines(a2)[1]).toBe(
      "Candidates kept: 2; editor's pick: candidate 2; miForge kept: candidate 1",
    );
    expect(a2Lines({ ...a2, kept: null })[1]).toContain('miForge kept: none');
  });
});
