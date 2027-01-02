/**
 * Saved drafts on the Onboard screen (ENH-014 PW4, FR-PW4-14, sweep row 9; PW4-D11). The Onboard
 * screen held one draft and nothing called `fetchDrafts`, so a draft left behind could be neither
 * found nor deleted from the UI (`forge_delete_draft` existed for agents).
 *
 * - **Open** puts the chosen draft's id in the URL, and the screen reads THAT draft: it creates
 *   none (the orphan-draft defect of 2026-10-17 must not come back).
 * - **Delete** takes a confirm step naming the draft. The draft on screen is not offered for
 *   deletion: open another first, so the screen never shows a draft that no longer exists.
 *   Deleting a draft touches no pack in the registry.
 */
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Callout } from '@/components/common/Callout';
import { FailureNotice } from '@/components/common/FailureNotice';
import { MonoId } from '@/components/common/MonoId';
import { formatEt } from '@/components/common/time';
import { deleteDraft, fetchDrafts } from '@/api/packDrafts';
import type { ApiFailure } from '@/api/errors';
import type { DraftRecord } from '@/types/packs';

export interface SavedDraftsProps {
  /** The draft on screen, which is marked and offers no delete. */
  readonly currentId: string;
  readonly onOpen: (draftId: string) => void;
}

function draftLabel(row: DraftRecord): string {
  return row.name === null ? `unnamed draft ${row.draft_id.slice(0, 8)}` : row.name;
}

export function SavedDrafts({ currentId, onOpen }: SavedDraftsProps): ReactNode {
  const [rows, setRows] = useState<readonly DraftRecord[] | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [confirming, setConfirming] = useState<DraftRecord | null>(null);
  const [busy, setBusy] = useState(false);

  const reload = useCallback(async () => {
    const result = await fetchDrafts();
    if (result.ok) {
      const sorted = [...result.value.drafts].sort((a, b) =>
        b.updated_at.localeCompare(a.updated_at),
      );
      setRows(sorted);
    } else {
      setFailure(result.failure);
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload, currentId]);

  const doDelete = async (row: DraftRecord): Promise<void> => {
    setBusy(true);
    const result = await deleteDraft(row.draft_id);
    setBusy(false);
    setConfirming(null);
    if (!result.ok) {
      setFailure(result.failure);
      return;
    }
    setFailure(null);
    await reload();
  };

  return (
    <Card className="mt-4" data-testid="saved-drafts">
      <div className="mb-2 text-heading">Saved drafts</div>
      {failure === null ? null : (
        <FailureNotice failure={failure} surface="the saved drafts" className="mb-2" />
      )}
      {rows === null ? (
        failure === null ? (
          <div className="text-hint text-dim">Reading the saved drafts…</div>
        ) : null
      ) : rows.length === 0 ? (
        <div className="text-hint text-dim">No draft is saved.</div>
      ) : (
        <ul className="stack-y-2" data-testid="saved-drafts-rows">
          {rows.map((row) => (
            <li
              key={row.draft_id}
              className="flex flex-wrap items-center gap-2 text-hint"
              data-testid={`saved-draft-${row.draft_id}`}
            >
              <span className="font-semibold">{draftLabel(row)}</span>
              <MonoId value={row.draft_id} truncateTo={8} className="text-dim" />
              <span className="text-dim">
                version {row.version} · step {row.current_step} of {row.step_count} · updated{' '}
                <span title={row.updated_at}>{formatEt(row.updated_at)}</span>
              </span>
              {row.draft_id === currentId ? (
                <span className="text-dim" data-testid={`saved-draft-current-${row.draft_id}`}>
                  (on screen)
                </span>
              ) : (
                <>
                  <Button
                    onClick={() => onOpen(row.draft_id)}
                    data-testid={`saved-draft-open-${row.draft_id}`}
                  >
                    Open
                  </Button>
                  <Button
                    className="text-red"
                    onClick={() => setConfirming(row)}
                    data-testid={`saved-draft-delete-${row.draft_id}`}
                  >
                    Delete
                  </Button>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
      {confirming === null ? null : (
        <Callout
          tone="warning"
          title={`Delete ${draftLabel(confirming)}?`}
          className="mt-3"
          data-testid="saved-draft-confirm"
        >
          Draft <MonoId value={confirming.draft_id} /> and every step answered in it go. No pack in
          the registry is touched.
          <div className="mt-2 flex flex-wrap gap-2">
            <Button
              variant="primary"
              disabled={busy}
              onClick={() => void doDelete(confirming)}
              data-testid="saved-draft-confirm-delete"
            >
              {busy ? 'Deleting…' : `Delete ${draftLabel(confirming)}`}
            </Button>
            <Button
              disabled={busy}
              onClick={() => setConfirming(null)}
              data-testid="saved-draft-keep"
            >
              Keep it
            </Button>
          </div>
        </Callout>
      )}
    </Card>
  );
}
