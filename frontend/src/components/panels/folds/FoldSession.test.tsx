/**
 * 026 FTASKS 4.x / 5.1: the equivalence session (the UI half of `forge_fold_equivalence_phase`)
 * and `FoldReport`.
 */
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as folds from '@/api/folds';
import type { FoldDetail, FoldReportDocument } from '@/api/folds';
import { FoldPage } from './FoldPage';
import { FoldReport, FoldSession, parsePrompts } from './FoldSession';

const PHASES_NEW = [
  { phase: 'floor', state: 'pending', scorings: 0 },
  { phase: 'reference', state: 'pending', scorings: 0 },
  { phase: 'candidate', state: 'pending', scorings: 0 },
  { phase: 'candidate_control', state: 'pending', scorings: 0 },
  { phase: 'non_vacuity', state: 'pending', scorings: 0 },
] as const;

const REPORT: FoldReportDocument = {
  fold_id: 'fold_aaaaaaaaaaaa',
  verdict: 'failed',
  noise_floor: 0.001,
  tolerance: 0.01,
  tolerance_multiple: 10,
  non_vacuity: 0.5,
  non_vacuity_multiple: 3,
  non_vacuous: true,
  within_tolerance: true,
  greedy_identical: false,
  fold_effect: 0.4,
  control: { effect: 0.05, disagreement: 0.45 },
  control_excess: 0.35,
  k: 2,
  positions: 2,
  prompts: [],
  dataset_version_id: 'dv1',
};

function detail(phases: FoldDetail['phases'], report: FoldReportDocument | null): FoldDetail {
  return {
    id: 'fold_aaaaaaaaaaaa',
    checkpoint_name: 'fold-run:0',
    base_checkpoint_name: 'base-run:5',
    pack_id: null,
    profile_id: 'jp_000000000001',
    lens_sha256: 'c'.repeat(64),
    primitive: 'projective_ablation',
    role: 'fold',
    control_of: null,
    outcome: 'written',
    refusal_code: null,
    equivalence: report === null ? 'unproven' : report.verdict,
    created_at: null,
    phases,
    report,
  };
}

afterEach(() => vi.restoreAllMocks());

describe('FoldSession', () => {
  it('sends the first floor with the typed prompt set and its version', async () => {
    vi.spyOn(folds, 'getFold').mockResolvedValue({ ok: true, value: detail(PHASES_NEW, null) });
    const run = vi.spyOn(folds, 'runFoldPhase').mockResolvedValue({
      ok: true,
      value: {
        fold_id: 'fold_aaaaaaaaaaaa',
        phase: 'floor',
        scores_sha256: 'e'.repeat(64),
        prompts: 1,
        phases: PHASES_NEW,
        equivalence: 'unproven',
        report: null,
      },
    });
    render(<FoldSession foldId="fold_aaaaaaaaaaaa" />);
    const score = await screen.findByTestId('fold-phase-floor');
    expect(score).toBeDisabled(); // no prompt set yet
    expect(screen.queryByTestId('fold-phase-reference')).toBeNull(); // only the next phase
    const user = userEvent.setup();
    const prompts = '[{"text":"The cat","token_ids":[1,2]}]';
    await user.click(screen.getByTestId('fold-prompts-input'));
    await user.paste(prompts);
    await user.type(screen.getByTestId('fold-dataset-version-input'), 'dv1');
    await user.click(score);
    await waitFor(() => expect(run).toHaveBeenCalledTimes(1));
    expect(run).toHaveBeenCalledWith('fold_aaaaaaaaaaaa', 'floor', {
      prompts: [{ text: 'The cat', token_ids: [1, 2] }],
      dataset_version_id: 'dv1',
    });
  });

  it('sends a later phase with no body', async () => {
    const phases = PHASES_NEW.map((p) =>
      p.phase === 'floor' ? { ...p, state: 'done' as const, scorings: 2 } : p,
    );
    vi.spyOn(folds, 'getFold').mockResolvedValue({ ok: true, value: detail(phases, null) });
    const run = vi.spyOn(folds, 'runFoldPhase').mockResolvedValue({
      ok: false,
      failure: { kind: 'transport', status: 0, cause: 'refused' },
    });
    render(<FoldSession foldId="fold_aaaaaaaaaaaa" />);
    await userEvent.setup().click(await screen.findByTestId('fold-phase-reference'));
    await waitFor(() => expect(run).toHaveBeenCalledTimes(1));
    expect(run).toHaveBeenCalledWith('fold_aaaaaaaaaaaa', 'reference', null);
  });

  it('shows the report once concluded', async () => {
    const done = PHASES_NEW.map((p) => ({ ...p, state: 'done' as const, scorings: 1 }));
    vi.spyOn(folds, 'getFold').mockResolvedValue({ ok: true, value: detail(done, REPORT) });
    render(<FoldSession foldId="fold_aaaaaaaaaaaa" />);
    expect(await screen.findByText('Failed')).toBeInTheDocument();
  });

  it('is opened from the fold list', async () => {
    vi.spyOn(folds, 'listFolds').mockResolvedValue({
      ok: true,
      value: { folds: [detail(PHASES_NEW, null)], count: 1 },
    });
    const get = vi
      .spyOn(folds, 'getFold')
      .mockResolvedValue({ ok: true, value: detail(PHASES_NEW, null) });
    render(<FoldPage />);
    await userEvent.setup().click(await screen.findByTestId('fold-open-fold_aaaaaaaaaaaa'));
    await waitFor(() => expect(get).toHaveBeenCalledWith('fold_aaaaaaaaaaaa'));
  });
});

describe('FoldReport', () => {
  it('states the floor, the tolerance, greedy identity and the control excess', () => {
    render(<FoldReport report={{ ...REPORT, verdict: 'proven', greedy_identical: true }} />);
    expect(screen.getByText('Proven')).toBeInTheDocument();
    expect(screen.getByText('Tolerance (10 x floor)')).toBeInTheDocument();
    expect(screen.getByText('Excess over the control')).toBeInTheDocument();
    expect(screen.getByText('0.3500')).toBeInTheDocument();
  });
});

describe('parsePrompts', () => {
  it('accepts only a non-empty list of {text, integer token_ids}', () => {
    expect(parsePrompts('[{"text":"a","token_ids":[1]}]')).toEqual([{ text: 'a', token_ids: [1] }]);
    expect(parsePrompts('[]')).toBeNull();
    expect(parsePrompts('[{"text":"a","token_ids":[1.5]}]')).toBeNull();
    expect(parsePrompts('nope')).toBeNull();
  });
});

describe('FoldReport minimum tolerance (D-026-T1, review 2 finding 8)', () => {
  it('shows the applied float-noise minimum on a zero floor', () => {
    render(
      <FoldReport
        report={{
          ...REPORT,
          noise_floor: 0,
          tolerance: 1.6e-6,
          minimum_tolerance: 1.6e-6,
          minimum_tolerance_applied: true,
        }}
      />,
    );
    expect(screen.getByText('Minimum tolerance (float noise)')).toBeInTheDocument();
    expect(screen.getByText('0.000001600 (applied: the floor was below it)')).toBeInTheDocument();
  });

  it('shows the minimum as not applied when 10 x the floor is larger', () => {
    render(
      <FoldReport
        report={{ ...REPORT, minimum_tolerance: 1e-6, minimum_tolerance_applied: false }}
      />,
    );
    expect(screen.getByText('0.000001000 (not applied)')).toBeInTheDocument();
  });
});
