/**
 * A folded checkpoint's equivalence mark (feature 026, FR-026.14; review 2 finding 4).
 *
 * The server says `proven`, `unproven`, `failed` or `control` for a checkpoint a fold wrote, and
 * `null` for any other. Every value but `proven` is marked, in **words**, never colour alone: an
 * unproven or failed fold, or a folded control, is refused `fold_not_proven` as a run's base and
 * in a pack, and the screen must say so before anyone tries. A proven fold reads "Fold proven".
 * One mark for the checkpoint screen (the manifest view) and the tree screen (each node).
 */
import type { ReactNode } from 'react';
import { asFoldEquivalence, type FoldEquivalence } from '@/api/folds';

const MARKS: Readonly<Record<FoldEquivalence, { label: string; sentence: string }>> = {
  proven: {
    label: 'Fold proven',
    sentence: 'Its equivalence session proved it; it may be a run’s base.',
  },
  unproven: {
    label: 'Fold unproven',
    sentence:
      'Its equivalence session has not proven it yet, so it cannot be a run’s base or go in a pack.',
  },
  failed: {
    label: 'Fold failed',
    sentence:
      'Its equivalence session failed; the report is kept. It cannot be a run’s base or go in a pack.',
  },
  control: {
    label: 'Folded control',
    sentence: 'A control fold for comparison only; it is never handed on.',
  },
};

export function FoldMark({ equivalence }: { readonly equivalence: unknown }): ReactNode {
  const value = asFoldEquivalence(equivalence);
  if (value === null) return null;
  const mark = MARKS[value];
  return (
    <div className="mt-1 text-hint" data-testid="fold-mark" data-fold-equivalence={value}>
      <span
        className={`rounded-control border px-1.5 py-0.5 ${
          value === 'proven' ? 'border-line text-text' : 'border-amber text-text'
        }`}
      >
        {mark.label}
      </span>
      <span className="ml-2 text-dim">{mark.sentence}</span>
    </div>
  );
}
