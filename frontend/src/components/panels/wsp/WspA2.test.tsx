import { describe, expect, it } from 'vitest';

import type { WspA2 } from '@/api/wsp';
import { a2Lines } from './WspRunPage';
import {
  EMPTY_START,
  FITTING_BLIND_SPOT,
  decodeStartDraft,
  draftFromRequest,
  startBody,
} from './WspStartForm';

const A2: WspA2 = {
  evaluations_used: 3,
  evaluations_budget: 20,
  candidates: 2,
  editor_pick: 2,
  never_evaluated: [1],
  abstained: false,
  transcript_chained: true,
  limits: { cell_time_s: 20, tool_chars: 4000, malformed_retries: 2 },
  fitting: {
    mode: 'no_fitting',
    solves: 0,
    refused: 1,
    scan: {
      sources: 4,
      flagged: [{ where: 'cell', call: 'pinv', line: 3 }],
      blind_spot: 'elementwise_hand_written_solve',
    },
  },
};

describe('A2 start fields (018 18.7)', () => {
  it('sends evaluations, fitting and action_limits only when entered', () => {
    const none = startBody(EMPTY_START, undefined);
    expect('fitting' in none || 'action_limits' in none || 'budgets' in none).toBe(false);
    const draft = {
      ...EMPTY_START,
      budgets: { evaluations: '5' },
      fitting: 'closed_form_only',
      actionLimits: { cell_time_s: '30', tool_chars: '6000', malformed_retries: '1' },
    };
    const body = startBody(draft, undefined);
    expect(body['budgets']).toEqual({ evaluations: 5 });
    expect(body['fitting']).toBe('closed_form_only');
    expect(body['action_limits']).toEqual({
      cell_time_s: 30,
      tool_chars: 6000,
      malformed_retries: 1,
    });
    // A partial set of limits sends none (the server takes the whole object).
    const partial = { ...draft, actionLimits: { cell_time_s: '30' } };
    expect('action_limits' in startBody(partial, undefined)).toBe(false);
  });

  it('round-trips through a stored draft and a frozen request', () => {
    const stored = { ...EMPTY_START, fitting: 'no_fitting', actionLimits: { tool_chars: '4000' } };
    const decoded = decodeStartDraft(JSON.parse(JSON.stringify(stored)));
    expect(decoded?.fitting).toBe('no_fitting');
    expect(decoded?.actionLimits).toEqual({ tool_chars: '4000' });
    const fromRun = draftFromRequest({
      fitting: 'closed_form_only',
      action_limits: { cell_time_s: 20, tool_chars: 4000, malformed_retries: 2 },
      budgets: { evaluations: 20 },
    });
    expect(fromRun.fitting).toBe('closed_form_only');
    expect(fromRun.actionLimits).toEqual({
      cell_time_s: '20',
      tool_chars: '4000',
      malformed_retries: '2',
    });
    expect(fromRun.budgets['evaluations']).toBe('20');
  });
});

describe('A2 run record (018 18.7)', () => {
  it('states the evaluations, candidates, pick, fitting and chain', () => {
    const lines = a2Lines(A2);
    expect(lines).toContain('Evaluations: 3 of 20');
    expect(lines).toContain("Candidates kept: 2; editor's pick: candidate 2; never evaluated: 1");
    expect(
      lines.some((l) =>
        l.startsWith('Fitting: no_fitting; solves 0, refused 1; scan flagged 1 of 4'),
      ),
    ).toBe(true);
    expect(lines).toContain('Transcript hash-chained: yes, verified at intake');
    expect(lines.some((l) => l.startsWith('Abstained'))).toBe(false);
  });

  it('leads with abstained when the editor submitted nothing admissible', () => {
    expect(a2Lines({ ...A2, abstained: true, editor_pick: null })[0]).toMatch(/^Abstained/);
  });

  it('names the scan blind spot', () => {
    expect(FITTING_BLIND_SPOT).toMatch(/written out by hand elementwise/);
  });
});
