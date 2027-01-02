/**
 * 026 FTASKS 5.1 / 5.2: the Folds screen and the fold's approval card.
 */
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as folds from '@/api/folds';
import type { FoldPlan } from '@/api/folds';
import { ApprovalCard, ACTION_LABEL, APPROVE_LABEL } from '@/components/approvals/ApprovalCard';
import type { Approval } from '@/api/approvals';
import { ROUTES } from '@/config/routes';
import { FoldPage, FoldPlanView } from './FoldPage';

const STEPS = [
  { phase: 'floor', needs: 'the base resident, no profile active', action: 'Load the base.' },
  { phase: 'reference', needs: 'the base resident, the profile active', action: 'Activate it.' },
];
const LENS = {
  state: 'verified',
  code: null,
  repo_id: 'org/lens',
  filename: 'l.pt',
  revision: 'main',
  sha256: 'a'.repeat(64),
} as const;
const FOLDABLE: FoldPlan = {
  foldable: true,
  refusals: [],
  conditions: [],
  primitive: 'projective_ablation',
  equivalence_plan: STEPS,
  lens: LENS,
  base_checkpoint: 'base-run:5',
  base_weights_sha256: 'b'.repeat(64),
  pack_id: null,
};
const REFUSED: FoldPlan = {
  ...FOLDABLE,
  foldable: false,
  refusals: [{ code: 'fold_lens_not_gated', message: 'The lens is not exactly GO.', details: {} }],
};

afterEach(() => vi.restoreAllMocks());

async function fill(): Promise<void> {
  const user = userEvent.setup();
  for (const [label, value] of [
    ['Base checkpoint', 'base-run:5'],
    ['Lens', 'llama-lens'],
    ['Intervention record', 'rec-1'],
    ['Served profile', 'jp_000000000001'],
  ] as const) {
    await user.type(screen.getByLabelText(label), value);
  }
}

describe('FoldPage', () => {
  it('is a registered screen', () => {
    expect(ROUTES.find((r) => r.id === 'folds')?.element).toBe(FoldPage);
  });

  it('plans with the typed body, and folds only a foldable plan with the same body', async () => {
    vi.spyOn(folds, 'listFolds').mockResolvedValue({ ok: true, value: { folds: [], count: 0 } });
    const plan = vi.spyOn(folds, 'planFold').mockResolvedValue({ ok: true, value: FOLDABLE });
    const request = vi.spyOn(folds, 'requestFold').mockResolvedValue({
      ok: true,
      value: {
        status: 'accepted',
        fold_id: 'fold_aaaaaaaaaaaa',
        task_id: null,
        equivalence: 'unproven',
      },
    });
    render(<FoldPage />);
    const foldButton = screen.getByRole('button', { name: 'Fold' });
    expect(foldButton).toBeDisabled();
    await fill();
    await userEvent.click(screen.getByRole('button', { name: 'Plan' }));
    const body = {
      base_checkpoint: 'base-run:5',
      lens_slug: 'llama-lens',
      intervention_record_id: 'rec-1',
      profile_id: 'jp_000000000001',
    };
    expect(plan).toHaveBeenCalledTimes(1);
    expect(plan).toHaveBeenCalledWith(body);
    await waitFor(() => expect(screen.getByRole('button', { name: 'Fold' })).toBeEnabled());
    await userEvent.click(screen.getByRole('button', { name: 'Fold' }));
    expect(request).toHaveBeenCalledTimes(1);
    expect(request).toHaveBeenCalledWith(body);
    expect(await screen.findByText('fold_aaaaaaaaaaaa')).toBeInTheDocument();
  });

  it('plans and folds a pack version with pack_id and no base checkpoint (D-026-P1)', async () => {
    vi.spyOn(folds, 'listFolds').mockResolvedValue({ ok: true, value: { folds: [], count: 0 } });
    const plan = vi
      .spyOn(folds, 'planFold')
      .mockResolvedValue({ ok: true, value: { ...FOLDABLE, pack_id: 'pk_1' } });
    const request = vi.spyOn(folds, 'requestFold').mockResolvedValue({
      ok: true,
      value: {
        status: 'accepted',
        fold_id: 'fold_bbbbbbbbbbbb',
        task_id: null,
        equivalence: 'unproven',
      },
    });
    const user = userEvent.setup();
    render(<FoldPage />);
    await user.selectOptions(screen.getByLabelText('Base from'), 'pack');
    await user.type(screen.getByLabelText('Base checkpoint'), 'not-sent:1');
    for (const [label, value] of [
      ['Pack version', 'pk_1'],
      ['Lens', 'llama-lens'],
      ['Intervention record', 'rec-1'],
      ['Served profile', 'jp_000000000001'],
    ] as const) {
      await user.type(screen.getByLabelText(label), value);
    }
    await user.click(screen.getByRole('button', { name: 'Plan' }));
    const body = {
      pack_id: 'pk_1',
      lens_slug: 'llama-lens',
      intervention_record_id: 'rec-1',
      profile_id: 'jp_000000000001',
    };
    expect(plan).toHaveBeenCalledWith(body);
    await waitFor(() => expect(screen.getByRole('button', { name: 'Fold' })).toBeEnabled());
    await user.click(screen.getByRole('button', { name: 'Fold' }));
    expect(request).toHaveBeenCalledTimes(1);
    expect(request).toHaveBeenCalledWith(body);
  });

  it('keeps Fold disabled on a refused plan and names every refusal', async () => {
    vi.spyOn(folds, 'listFolds').mockResolvedValue({ ok: true, value: { folds: [], count: 0 } });
    vi.spyOn(folds, 'planFold').mockResolvedValue({ ok: true, value: REFUSED });
    render(<FoldPage />);
    await fill();
    await userEvent.click(screen.getByRole('button', { name: 'Plan' }));
    expect(await screen.findByText('fold_lens_not_gated')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Fold' })).toBeDisabled();
  });

  it('shows the equivalence phases in order', () => {
    render(<FoldPlanView plan={FOLDABLE} />);
    const items = screen.getByRole('list', { name: 'Equivalence phases' }).querySelectorAll('li');
    expect([...items].map((li) => li.textContent?.split(':')[0])).toEqual(['floor', 'reference']);
  });
});

describe('the fold approval card (5.2)', () => {
  const approval: Approval = {
    approval_id: 'apr_' + '2'.repeat(32),
    action: 'intervention_fold',
    status: 'pending',
    summary: {
      route: 'POST /api/v1/folds',
      base_checkpoint: 'base-run:5',
      lens_slug: 'llama-lens',
      intervention_record_id: 'rec-1',
      profile_id: 'jp_000000000001',
      plan: FOLDABLE,
      jlens_impact: { state: 'unknown', reason: 'miServer unread' },
    },
    requested_by: 'agent:forge-mcp',
    decided_by: null,
    reason: null,
    result: null,
    error: null,
    created_at: '2026-12-19T10:00:00+00:00',
    decided_at: null,
    expires_at: '2026-12-19T10:10:00+00:00',
    payload: {},
  };

  it('names the action, and renders the plan rather than its JSON', () => {
    expect(ACTION_LABEL.intervention_fold).toMatch(/fold/i);
    expect(APPROVE_LABEL.intervention_fold).toMatch(/^Approve .+/);
    render(<ApprovalCard approval={approval} />);
    const plan = screen.getByTestId(`approval-fold-plan-apr_${'2'.repeat(32)}`);
    expect(plan).toHaveTextContent('Foldable');
    expect(screen.getByTestId(`approval-summary-apr_${'2'.repeat(32)}`)).not.toHaveTextContent(
      'equivalence_plan',
    );
    expect(screen.getByText('llama-lens')).toBeInTheDocument();
  });
});
