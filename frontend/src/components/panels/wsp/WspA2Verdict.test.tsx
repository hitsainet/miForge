/**
 * 016 A2 (D29-D33; FTASKS 30.7): the run page shows the K controls (summary plus detail), each
 * set's resample unit, the not-blind flag and a mixed verdict as mixed:<first guard>.
 */
import { describe, expect, it } from 'vitest';

import { controlsSummary, notBlindLine, resampleUnits, verdictValueText } from './WspRunPage';

const controls = [
  {
    label: 'control',
    n: 0,
    seed: 10,
    variant: 'permuted',
    selection: 'selected',
    step: null,
    evaluations: 0,
  },
  {
    label: 'control:1',
    n: 1,
    seed: 11,
    variant: 'targeted',
    selection: 'selected',
    step: 0.5,
    evaluations: 9,
  },
  {
    label: null,
    n: 2,
    seed: 12,
    variant: 'targeted',
    selection: 'not_selected',
    step: null,
    evaluations: 9,
  },
  {
    label: 'control:3',
    n: 3,
    seed: 13,
    variant: 'untargeted',
    selection: 'selected',
    step: -1,
    evaluations: 9,
  },
  {
    label: null,
    n: 4,
    seed: 14,
    variant: 'untargeted',
    selection: 'not_selected',
    step: null,
    evaluations: 9,
  },
  {
    label: 'control:5',
    n: 5,
    seed: 15,
    variant: 'same_support',
    selection: 'selected',
    step: null,
    evaluations: 0,
  },
];

describe('[wsp] A2 verdict lines', () => {
  it('renders a stored mixed as mixed:<first guard> and other values as they are', () => {
    expect(
      verdictValueText({
        value: 'mixed',
        mixed_guards: ['recall_at_bar:eval', 'affine_dominance'],
      }),
    ).toBe('mixed:recall_at_bar:eval');
    expect(verdictValueText({ value: 'not_significant', mixed_guards: [] })).toBe(
      'not_significant',
    );
  });

  it('summarises the controls, counting not_selected directions rather than dropping them', () => {
    const line = controlsSummary({
      controls,
      control_selection: { k: 2, n_eval: 9 },
      same_support: 'applied',
    });
    expect(line).toBe(
      'Controls: K = 2; targeted 1 selected, 1 not selected; untargeted 1 selected, 1 not selected; same-support applied; N_eval 9',
    );
    expect(controlsSummary({ value: 'improved' })).toBeNull();
  });

  it('names the device the controls were measured on, and nothing for an older verdict', () => {
    const base = { controls, same_support: 'applied' };
    expect(
      controlsSummary({
        ...base,
        control_selection: {
          k: 2,
          n_eval: 9,
          measure_device: { kind: 'cuda', gpu_uuid: 'GPU-abc', name: 'RTX Test' },
        },
      }),
    ).toMatch(/; measured on RTX Test GPU-abc$/);
    expect(
      controlsSummary({
        ...base,
        control_selection: {
          k: 2,
          n_eval: 9,
          measure_device: { kind: 'cpu', gpu_uuid: null, name: null },
        },
      }),
    ).toMatch(/; measured on cpu$/);
    expect(controlsSummary({ ...base, control_selection: { k: 2, n_eval: 9 } })).not.toContain(
      'measured on',
    );
  });

  it('names each set resample unit, and nothing for a verdict from before A2', () => {
    expect(
      resampleUnits({
        per_set: [
          { name: 'eval', resample_unit: 'group:source' },
          { name: 'everyday', resample_unit: 'row' },
        ],
      }),
    ).toBe('Resampled by: eval group:source, everyday row');
    expect(resampleUnits({ per_set: [{ name: 'eval' }] })).toBeNull();
  });

  it('shows not_blind as a flag, and nothing when blind', () => {
    expect(notBlindLine({ value: 'improved', not_blind: ['heldout_reused:eval'] })).toContain(
      'heldout_reused:eval',
    );
    expect(notBlindLine({ value: 'improved', not_blind: [] })).toBeNull();
  });
});
