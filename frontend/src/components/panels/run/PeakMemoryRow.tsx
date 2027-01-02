import type { ReactNode } from 'react';

import type { PeakMemoryBlock } from '@/types/run';

/**
 * The run's measured peak GPU memory (operator decision 2026-12-20, "Measure, then refit"):
 * what the allocator held at its highest, beside what the budget estimate projected. The
 * figure the activation coefficient is refitted from.
 */
export function PeakMemoryRow({ peak }: { readonly peak: PeakMemoryBlock | null }): ReactNode {
  return (
    <div className="mb-4 text-hint" data-testid="run-peak-memory">
      <span className="text-dim">Peak GPU memory: </span>
      {peak === null || peak.allocated_gib === null ? (
        <span data-testid="run-peak-memory-absent">not measured</span>
      ) : (
        <span data-testid="run-peak-memory-value">
          {peak.allocated_gib} GiB allocated
          {peak.reserved_gib === null ? null : `, ${peak.reserved_gib} GiB reserved`}
        </span>
      )}
    </div>
  );
}
