/**
 * A training run's read-only records, the twins of the MCP run reads (`forge_get_run_definition`,
 * `forge_get_run_review`, `forge_get_run_stop_conditions`, `forge_list_boundaries`,
 * `forge_get_scores_at_step`, `forge_get_batch`, `forge_get_checkpoint_lineage`).
 */
import type { ReactNode } from 'react';
import {
  fetchBatch,
  fetchCheckpointLineage,
  fetchRunReview,
  fetchScoresAtStep,
} from '@/api/records';
import { fetchBoundaries, fetchRunDefinition, fetchStopConditions } from '@/api/runs';
import { RecordsPanel, type RecordSpec } from '@/components/common/Records';

const STEP = { name: 'step', label: 'Step', entry: 'number' } as const;

export function RunRecords({ runId }: { readonly runId: string }): ReactNode {
  const records: readonly RecordSpec[] = [
    { key: 'definition', label: 'Definition', load: () => fetchRunDefinition(runId) },
    { key: 'review', label: 'Review', load: () => fetchRunReview(runId) },
    { key: 'stop-conditions', label: 'Stop conditions', load: () => fetchStopConditions(runId) },
    { key: 'boundaries', label: 'Boundaries', load: () => fetchBoundaries(runId) },
    {
      key: 'scores-at-step',
      label: 'Scores at a step',
      params: [STEP],
      load: (p) => fetchScoresAtStep(runId, p['step'] ?? ''),
    },
    {
      key: 'batch',
      label: 'One batch',
      params: [
        {
          name: 'batch',
          label: 'Batch digest',
          entry: 'id-fallback',
          reason: 'a batch digest is shown in the step log',
        },
      ],
      load: (p) => fetchBatch(runId, p['batch'] ?? ''),
    },
    {
      key: 'checkpoint-lineage',
      label: 'Checkpoint lineage',
      params: [STEP],
      load: (p) => fetchCheckpointLineage(runId, p['step'] ?? ''),
    },
  ];
  return <RecordsPanel title="Run records" records={records} testId="run-records" />;
}
