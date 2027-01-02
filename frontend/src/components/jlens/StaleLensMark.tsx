/**
 * Where a lens stops holding, on a lineage or tree node (feature 024).
 *
 * A lens fitted on the parent's weights does not hold for this node's weights when they differ.
 * The mark is **text**, never colour alone: "Lens boundary: trained". An identical re-save carries
 * no mark. A node whose parent could not be compared says so ("not compared"), which is never a
 * pass. The server's sentence is shown beside the label, so the reason is in words.
 */
import type { ReactNode } from 'react';
import type { StaleLensReason } from '@/api/jlens';

/** The label after "Lens boundary:", for each reason that marks a node. */
export const STALE_LENS_LABELS: Readonly<Record<Exclude<StaleLensReason, 'identical'>, string>> = {
  trained: 'trained',
  merged: 'adapter merged',
  folded: 'intervention folded',
  adapter_applied: 'adapter applied',
  trained_from_base: 'trained from the base model',
  tokenizer_changed: 'tokenizer changed',
  not_compared: 'not compared',
};

export interface StaleLensMarkProps {
  readonly boundary: boolean | null | undefined;
  readonly reason: StaleLensReason | undefined;
  readonly sentence?: string | null | undefined;
}

export function StaleLensMark({ boundary, reason, sentence }: StaleLensMarkProps): ReactNode {
  // `false` is the server's "identical": the boolean decides, whatever the reason says.
  if (boundary === undefined || boundary === false) return null;
  if (reason === undefined || reason === 'identical') return null;
  const label = STALE_LENS_LABELS[reason];
  return (
    <div className="mt-1 text-hint" data-testid="stale-lens-mark" data-stale-lens-reason={reason}>
      <span
        className={`rounded-control border px-1.5 py-0.5 ${
          boundary === null ? 'border-line text-dim' : 'border-amber text-text'
        }`}
      >
        Lens boundary: {label}
      </span>
      {sentence === undefined || sentence === null || sentence === '' ? null : (
        <span className="ml-2 text-dim">{sentence}</span>
      )}
    </div>
  );
}
