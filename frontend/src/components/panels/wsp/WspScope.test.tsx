import { describe, expect, it } from 'vitest';

import { ACQUISITION_BOUNDARY, acquisitionLine, outOfScopeLine, scopeLine } from './acquisition';
import { EMPTY_START, decodeStartDraft, draftFromRequest, startBody } from './WspStartForm';

describe('016 A2: objective and scope (FR-016.61), acquisition (FR-016.65)', () => {
  it('always sends objective, and scope only when a part is named', () => {
    const draft = { ...EMPTY_START, objective: 'cut false alarms' };
    const body = startBody(draft, undefined);
    expect(body['objective']).toBe('cut false alarms');
    expect('scope' in body).toBe(false);
    expect(startBody(EMPTY_START, undefined)['objective']).toBe('');
    const scoped = startBody(
      { ...draft, scopeTensors: 'weight, bias', scopeMetrics: ' auroc ' },
      undefined,
    );
    expect(scoped['scope']).toEqual({ tensors: ['weight', 'bias'], metrics: ['auroc'] });
    expect(startBody({ ...draft, scopeMetrics: 'auroc' }, undefined)['scope']).toEqual({
      metrics: ['auroc'],
    });
  });

  it('round-trips through a stored draft and a frozen request', () => {
    const stored = { ...EMPTY_START, objective: 'o', scopeTensors: 'w', scopeMetrics: 'auroc' };
    expect(decodeStartDraft(JSON.parse(JSON.stringify(stored)))).toMatchObject({
      objective: 'o',
      scopeTensors: 'w',
      scopeMetrics: 'auroc',
    });
    const draft = draftFromRequest({
      objective: 'repair it',
      scope: { tensors: ['weight'], metrics: ['auroc', 'recall_at_bar'] },
    });
    expect(draft.objective).toBe('repair it');
    expect(draft.scopeTensors).toBe('weight');
    expect(draft.scopeMetrics).toBe('auroc, recall_at_bar');
  });

  it('shows the scope, the out-of-scope moves and the acquisition label', () => {
    expect(scopeLine({ scope: { tensors: null, metrics: ['auroc'] } })).toBe(
      'Scope: tensors every editable tensor; metrics auroc',
    );
    expect(scopeLine({})).toBeNull();
    expect(outOfScopeLine({ out_of_scope_moves: ['tensor:bias', 'eval:recall_at_bar'] })).toBe(
      'Outside the declared scope: tensor:bias, eval:recall_at_bar',
    );
    expect(outOfScopeLine({ value: 'improved' })).toBeNull();
    expect(acquisitionLine({ acquisition: true })).toBe(`Acquisition. ${ACQUISITION_BOUNDARY}`);
    expect(acquisitionLine({ value: 'improved' })).toBeNull();
    expect(ACQUISITION_BOUNDARY).toContain('WSP repairs; it does not acquire');
  });
});
