/**
 * A checkpoint row's two F5 actions (ENH-014 PW4): **Branch from here** (FR-PW4-5, sweep row
 * 35) and **Verify weights** (FR-PW4-6, row 36). Both had MCP tools (`forge_plan_branch`,
 * `forge_verify_checkpoint`) and no screen.
 *
 * **A branch is planned here and defined in New run** (PW4-D10). `POST .../branch` only plans:
 * it answers the new run's id, its parent and `optimizer.state: fresh` (a branch never carries
 * another run's trainer state, so the loss discontinuity is logged), and says to define the run
 * with `model_source.resume_from {run_id, step}`. "Define it in New run" opens New run with that
 * `resume_from` filled in, so the plan is one the operator can act on.
 *
 * **Verify never repairs** (FR-005.27): a mismatch is the backend's `checkpoint_hash_mismatch`
 * with both digests, rendered as a refusal; this row offers no way to rewrite the manifest.
 */
import { useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { Callout } from '@/components/common/Callout';
import { FailureNotice } from '@/components/common/FailureNotice';
import { Field, Input } from '@/components/common/Field';
import { MonoId } from '@/components/common/MonoId';
import { useNavigation } from '@/contexts/NavigationContext';
import type { ApiFailure } from '@/api/errors';
import {
  branchFromCheckpoint,
  verifyCheckpoint,
  type BranchPlan,
  type CheckpointVerified,
} from '@/api/checkpoints';
import type { TreeNode } from '@/types/tree';
import { BRANCH_PARAMS } from '@/components/panels/newrun/branchParams';

export function BranchFromHere({ node }: { readonly node: TreeNode }): ReactNode {
  const navigation = useNavigation();
  const [open, setOpen] = useState(false);
  const [newRunId, setNewRunId] = useState('');
  const [busy, setBusy] = useState(false);
  const [plan, setPlan] = useState<BranchPlan | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);

  const ask = async (): Promise<void> => {
    setBusy(true);
    setFailure(null);
    const result = await branchFromCheckpoint(node.run_id, node.step, { run_id: newRunId.trim() });
    setBusy(false);
    if (result.ok) setPlan(result.value);
    else {
      setPlan(null);
      setFailure(result.failure);
    }
  };

  if (!open) {
    return (
      <Button onClick={() => setOpen(true)} data-testid={`branch-open-${node.name}`}>
        Branch from here
      </Button>
    );
  }

  return (
    <div className="mt-2 w-full" data-testid={`branch-${node.name}`}>
      {plan === null ? (
        <div className="flex flex-wrap items-end gap-2">
          <Field
            label="New run identifier"
            hint="A branch is a new run, so it needs its own identifier. Planning starts nothing."
          >
            {({ id, describedBy }) => (
              <Input
                id={id}
                aria-describedby={describedBy}
                value={newRunId}
                onChange={(event) => setNewRunId(event.target.value)}
                entry="new-name"
                data-testid={`branch-run-id-${node.name}`}
              />
            )}
          </Field>
          <Button
            disabled={busy || newRunId.trim().length === 0}
            onClick={() => void ask()}
            data-testid={`branch-plan-${node.name}`}
          >
            {busy ? 'Planning…' : 'Plan the branch'}
          </Button>
          <Button onClick={() => setOpen(false)}>Close</Button>
        </div>
      ) : (
        <Callout tone="info" title="Branch plan" data-testid={`branch-plan-result-${node.name}`}>
          New run <MonoId value={plan.plan.run_id} /> starts from{' '}
          <MonoId value={plan.plan.parent} /> (step {plan.plan.step}) with optimizer state{' '}
          {plan.plan.optimizer.state}. A branch starts its optimizer fresh, so its loss curve is
          discontinuous at the branch point; the discontinuity is logged. Nothing has been defined
          or started.
          <div className="mt-2">
            <Button
              variant="primary"
              onClick={() =>
                navigation.go('new-run', {
                  [BRANCH_PARAMS.run]: plan.plan.source_run_id,
                  [BRANCH_PARAMS.step]: String(plan.plan.step),
                  [BRANCH_PARAMS.newRun]: plan.plan.run_id,
                })
              }
              data-testid={`branch-define-${node.name}`}
            >
              Define it in New run
            </Button>
          </div>
        </Callout>
      )}
      {failure === null ? null : (
        <FailureNotice failure={failure} surface="the branch plan" className="mt-2" />
      )}
    </div>
  );
}

export function VerifyWeights({ node }: { readonly node: TreeNode }): ReactNode {
  const [busy, setBusy] = useState(false);
  const [verified, setVerified] = useState<CheckpointVerified | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);

  const act = async (): Promise<void> => {
    setBusy(true);
    const result = await verifyCheckpoint(node.run_id, node.step);
    setBusy(false);
    if (result.ok) {
      setFailure(null);
      setVerified(result.value);
    } else {
      setVerified(null);
      setFailure(result.failure);
    }
  };

  return (
    <>
      <Button
        disabled={busy}
        onClick={() => void act()}
        title="Recompute the weights digest over the bytes on disk and compare it with the manifest. Changes nothing."
        data-testid={`verify-${node.name}`}
      >
        {busy ? 'Verifying…' : 'Verify weights'}
      </Button>
      {verified === null ? null : (
        <div className="mt-2 w-full text-hint text-dim" data-testid={`verify-result-${node.name}`}>
          The weights match their manifest: expected <MonoId value={verified.expected} />, read{' '}
          <MonoId value={verified.actual} />.
        </div>
      )}
      {failure === null ? null : (
        <FailureNotice
          failure={failure}
          surface={`verifying ${node.name}`}
          className="mt-2 w-full"
          data-testid={`verify-failure-${node.name}`}
        />
      )}
    </>
  );
}
