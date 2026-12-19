/**
 * A pack version's Clone and Delete (ENH-014 PW4; FR-PW4-11, FR-PW4-10; sweep rows 18, 17).
 * Both had MCP tools (`forge_clone_pack`; `forge_delete_pack`, whose agent call waits for a
 * `delete` approval) and no screen.
 *
 * - **Clone** makes a new pack pinning the same parts (FR-007.12): references, not resolution
 *   facts. It asks for the new pack's name, and optionally its version (the route's own default
 *   is `1`), then the listing reloads and scrolls to the new pack.
 * - **Delete this version** takes a confirm step naming exactly what goes (PW4-D5b). Deleting a
 *   pack deletes no part. A version a run cites is refused `pack_in_use` (E11), shown by name.
 */
import { useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { Callout } from '@/components/common/Callout';
import { FailureNotice } from '@/components/common/FailureNotice';
import { Field, Input } from '@/components/common/Field';
import type { ApiFailure } from '@/api/errors';
import { clonePack, deletePack } from '@/api/packs';
import type { PackListingRow } from '@/types/packs';

export interface PackVersionActionsProps {
  readonly pack: PackListingRow;
  /** Called after a clone with the new pack, or after a delete with `null`. */
  readonly onChanged: (created: PackListingRow | null) => void;
}

export function PackVersionActions({ pack, onChanged }: PackVersionActionsProps): ReactNode {
  const [mode, setMode] = useState<'view' | 'clone' | 'confirm-delete'>('view');
  const [into, setInto] = useState('');
  const [version, setVersion] = useState('');
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const label = `${pack.pack_id} version ${pack.version}`;

  const doClone = async (): Promise<void> => {
    setBusy(true);
    const result = await clonePack(pack.pack_id, pack.version, {
      into: into.trim(),
      ...(version.trim().length === 0 ? {} : { version: version.trim() }),
    });
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      return;
    }
    setFailure(null);
    setMode('view');
    setInto('');
    setVersion('');
    onChanged(result.value);
  };

  const doDelete = async (): Promise<void> => {
    setBusy(true);
    const result = await deletePack(pack.pack_id, pack.version);
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      setMode('view');
      return;
    }
    setFailure(null);
    setMode('view');
    onChanged(null);
  };

  return (
    <div className="mt-2 w-full">
      {mode === 'view' ? (
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => setMode('clone')} data-testid={`pack-clone-open-${pack.pack_id}`}>
            Clone
          </Button>
          <Button
            className="text-red"
            onClick={() => setMode('confirm-delete')}
            data-testid={`pack-delete-open-${pack.pack_id}`}
          >
            Delete this version
          </Button>
        </div>
      ) : null}
      {mode === 'clone' ? (
        <div className="flex flex-wrap items-end gap-2" data-testid={`pack-clone-${pack.pack_id}`}>
          <Field label="New pack name" hint="The clone pins the same parts under this name.">
            {({ id, describedBy }) => (
              <Input
                id={id}
                aria-describedby={describedBy}
                value={into}
                onChange={(event) => setInto(event.target.value)}
                entry="new-name"
                data-testid={`pack-clone-into-${pack.pack_id}`}
              />
            )}
          </Field>
          <Field label="Version" hint="Optional. Left empty, the clone is version 1.">
            {({ id, describedBy }) => (
              <Input
                id={id}
                aria-describedby={describedBy}
                value={version}
                onChange={(event) => setVersion(event.target.value)}
                entry="new-name"
                data-testid={`pack-clone-version-${pack.pack_id}`}
              />
            )}
          </Field>
          <Button
            variant="primary"
            disabled={busy || into.trim().length === 0}
            onClick={() => void doClone()}
            data-testid={`pack-clone-confirm-${pack.pack_id}`}
          >
            {busy ? 'Cloning…' : `Clone ${label}`}
          </Button>
          <Button onClick={() => setMode('view')}>Close</Button>
        </div>
      ) : null}
      {mode === 'confirm-delete' ? (
        <Callout
          tone="warning"
          title={`Delete ${label}?`}
          data-testid={`pack-confirm-delete-${pack.pack_id}`}
        >
          This removes the pack version from the registry. No part is deleted: the parts stay where
          they are. A version that a run cites cannot be deleted.
          <div className="mt-2 flex flex-wrap gap-2">
            <Button
              variant="primary"
              disabled={busy}
              onClick={() => void doDelete()}
              data-testid={`pack-delete-confirm-${pack.pack_id}`}
            >
              {busy ? 'Deleting…' : `Delete ${label}`}
            </Button>
            <Button
              disabled={busy}
              onClick={() => setMode('view')}
              data-testid={`pack-delete-cancel-${pack.pack_id}`}
            >
              Keep it
            </Button>
          </div>
        </Callout>
      ) : null}
      {failure === null ? null : (
        <FailureNotice
          failure={failure}
          surface={`the change to ${label}`}
          className="mt-2"
          data-testid={`pack-action-failure-${pack.pack_id}`}
        />
      )}
    </div>
  );
}
