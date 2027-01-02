/**
 * Where a saved base came from (024 11.2 option A): the manifest's `imported_from`, which the
 * checkpoint index (`forge_list_all_checkpoints`, `forge_get_checkpoint`) and the tree carry.
 *
 * A saved base ran no training step, so its `signal_source` is null; without this line the
 * screen showed a blank where the MCP answer names a Hub repository or a directory (operator
 * rule 2026-11-29: every capability in both the UI and the MCP server).
 */
import type { ReactNode } from 'react';
import type { ImportedFrom } from '@/types/run';

/** "Hub <repo> @ <revision, 8 chars>" or "local directory <path>"; the kind is named when unknown. */
export function baseOriginText(origin: ImportedFrom): string {
  if (origin.source_kind === 'hub') {
    const rev = origin.revision ? ` @ ${origin.revision.slice(0, 8)}` : '';
    return `Hub ${origin.source}${rev}`;
  }
  if (origin.source_kind === 'local_directory') return `local directory ${origin.source}`;
  return `${origin.source_kind} ${origin.source}`;
}

export function BaseOrigin({
  origin,
}: {
  readonly origin: ImportedFrom | null | undefined;
}): ReactNode {
  if (origin === null || origin === undefined) return null;
  return (
    <div className="mt-1 text-hint" data-testid="base-origin">
      <span className="text-dim">Saved base · </span>
      <span title={`source weights sha256 ${origin.source_weights_sha256}`}>
        {baseOriginText(origin)}
      </span>
    </div>
  );
}
