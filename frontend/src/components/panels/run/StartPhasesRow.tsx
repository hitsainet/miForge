import type { ReactNode } from 'react';

import type { StartPhase } from '@/types/run';

/** Plain words for the worker's start-up phases (`training/start_phases.py`). */
const LABELS: Readonly<Record<string, string>> = {
  verifying_checkpoint: 'verifying the checkpoint',
  loading_model_and_tokenizer: 'loading the model and tokenizer',
  preparing_run_type: 'preparing the run type',
  building_optimizer: 'building the optimizer',
  taking_steps: 'taking steps',
};

export function phaseLabel(phase: string): string {
  return LABELS[phase] ?? phase;
}

/**
 * What the worker is doing before step 1 (2026-12-26): until now the page showed nothing
 * between submit and the first step while a model loaded. Shown until the first step lands;
 * the full list, with times, stays in the details.
 */
export function StartPhasesRow({
  phases,
  lastStep,
}: {
  readonly phases: readonly StartPhase[] | null;
  readonly lastStep: number | null;
}): ReactNode {
  const current = phases?.at(-1);
  if (phases == null || current === undefined) return null;
  return (
    <div className="mb-4 text-hint" data-testid="run-start-phases">
      {lastStep === null ? (
        <span data-testid="run-start-phase-current">
          <span className="text-dim">Starting: </span>
          {phaseLabel(current.phase)} (since {new Date(current.at).toLocaleTimeString()})
        </span>
      ) : null}
      <details>
        <summary className="text-dim">Start-up phases</summary>
        <ol data-testid="run-start-phase-list">
          {phases.map((p) => (
            <li key={`${p.phase}-${p.at}`}>
              {phaseLabel(p.phase)}: {new Date(p.at).toLocaleString()}
            </li>
          ))}
        </ol>
      </details>
    </div>
  );
}
