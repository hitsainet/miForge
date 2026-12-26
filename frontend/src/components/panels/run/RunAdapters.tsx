/**
 * The run's adapters (2026-12-24, defect 3). An adapter run saves adapters under
 * `<root>/<run>/adapters/step-NNNNNN`, never a checkpoint, so the checkpoint panel below says
 * "no checkpoint" for it while its saves exist. This lists them, newest first, with the step,
 * the name and the merge action; the merge's refusal is F8's and is rendered, not re-derived.
 */
import { useState, type ReactNode } from 'react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { MonoId } from '@/components/common/MonoId';
import { FailureNotice } from '@/components/common/FailureNotice';
import { mergeAdapter } from '@/api/adapters';
import type { ApiFailure } from '@/api/errors';
import { useNavigation } from '@/contexts/NavigationContext';
import type { AdapterRow } from '@/types/tree';

function AdapterItem({ row }: { readonly row: AdapterRow }): ReactNode {
  const navigation = useNavigation();
  const [note, setNote] = useState<string | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const merge = async (): Promise<void> => {
    const result = await mergeAdapter(row.name);
    if (result.ok) {
      const body = result.value as { readonly note?: unknown };
      setFailure(null);
      setNote(typeof body.note === 'string' ? body.note : 'The merge was admitted.');
    } else {
      setNote(null);
      setFailure(result.failure);
    }
  };
  return (
    <li className="flex flex-wrap items-center gap-2" data-testid={`run-adapter-${row.step}`}>
      <span className="text-hint">step {row.step}</span>
      <MonoId value={row.name} />
      <Button onClick={() => void merge()}>Merge into weights</Button>
      <Button onClick={() => navigation.go('checkpoints', { node: row.name })}>
        Open in the forest
      </Button>
      {note === null ? null : (
        <span role="status" className="text-hint">
          {note}
        </span>
      )}
      {failure === null ? null : <FailureNotice failure={failure} surface="the merge" />}
    </li>
  );
}

export function RunAdapters({ adapters }: { readonly adapters: readonly AdapterRow[] }): ReactNode {
  if (adapters.length === 0) return null;
  return (
    <Card className="mb-4" data-testid="run-adapters">
      <div className="mb-2 text-heading">Adapters saved by this run</div>
      <p className="mb-2 text-hint text-dim">
        This run trains an adapter, so its save points are adapters rather than checkpoints. Merge
        one to write it into a new checkpoint of its base.
      </p>
      <ul className="stack-y-1">
        {adapters.map((row) => (
          <AdapterItem key={row.name} row={row} />
        ))}
      </ul>
    </Card>
  );
}
