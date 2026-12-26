/**
 * Re-verdicts on the WSP run page (016 FTASKS 30.8; operator 2026-12-20). The twin of three MCP
 * tools: **Preview re-verdict** (`forge_wsp_preview_reverdict`), **Record re-verdict**
 * (`forge_wsp_record_reverdict`) and the recorded list (`forge_wsp_list_reverdicts`).
 *
 * A re-verdict reads only the stored verdict and concludes its value again under today's rules;
 * the stored verdict is never changed. What it cannot re-apply (rules that need a scorer window)
 * is listed under each one, so it is never read as a fresh measurement.
 */
import { useEffect, useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { FailureNotice } from '@/components/common/FailureNotice';
import { MonoId } from '@/components/common/MonoId';
import type { ApiFailure } from '@/api/errors';
import {
  listWspReverdicts,
  previewWspReverdict,
  recordWspReverdict,
  type WspReverdict as Reverdict,
} from '@/api/wsp';

export function reverdictLine(r: Reverdict): string {
  const change = r.moved ? `${r.previous_value} → ${r.value}` : `${r.value} (unchanged)`;
  const guards = r.mixed_guards.length > 0 ? `; mixed guards: ${r.mixed_guards.join(', ')}` : '';
  return `${change}${guards}`;
}

function One({ r, testId }: { readonly r: Reverdict; readonly testId: string }): ReactNode {
  return (
    <li className="mt-1" data-testid={testId}>
      <span>{reverdictLine(r)}</span>{' '}
      <span className="text-dim">
        re-reads <MonoId value={r.verdict_id} />, supersedes <MonoId value={r.supersedes} />
        {r.reverdict_id !== null ? (
          <>
            {' '}
            as <MonoId value={r.reverdict_id} />
          </>
        ) : null}
      </span>
      {r.not_reevaluated.length > 0 ? (
        <div className="text-hint text-dim">
          Not re-evaluated: {r.not_reevaluated.map((g) => g.rule).join(', ')}
        </div>
      ) : null}
    </li>
  );
}

export function WspReverdicts({ runId }: { readonly runId: string }): ReactNode {
  const [items, setItems] = useState<readonly Reverdict[]>([]);
  const [preview, setPreview] = useState<Reverdict | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [busy, setBusy] = useState(false);

  const reload = (): void => {
    void listWspReverdicts(runId).then((result) => {
      if (result.ok) setItems(result.value.items);
    });
  };
  useEffect(reload, [runId]);

  const act = (
    call: () => Promise<{ ok: true; value: Reverdict } | { ok: false; failure: ApiFailure }>,
    after?: () => void,
  ): void => {
    setBusy(true);
    void call().then((result) => {
      setBusy(false);
      if (result.ok) {
        setFailure(null);
        setPreview(result.value.recorded ? null : result.value);
        after?.();
      } else {
        setFailure(result.failure);
      }
    });
  };

  return (
    <div className="mt-3" data-testid="wsp-run-reverdicts">
      <h3 className="font-medium">Re-verdicts</h3>
      <p className="text-hint text-dim">
        The stored verdict concluded again under today&apos;s rules. The stored verdict is kept;
        each record names it.
      </p>
      <div className="mt-1 flex flex-wrap gap-2">
        <Button
          data-testid="wsp-reverdict-preview-action"
          disabled={busy}
          onClick={() => act(() => previewWspReverdict(runId))}
        >
          Preview re-verdict
        </Button>
        <Button
          data-testid="wsp-reverdict-record-action"
          disabled={busy}
          onClick={() => act(() => recordWspReverdict(runId), reload)}
        >
          Record re-verdict
        </Button>
      </div>
      {failure !== null ? <FailureNotice failure={failure} surface="Re-verdicts" /> : null}
      {preview !== null ? (
        <ul>
          <One r={preview} testId="wsp-run-reverdict-preview" />
        </ul>
      ) : null}
      {items.length > 0 ? (
        <ul data-testid="wsp-run-reverdict-list">
          {items.map((r) => (
            <One key={r.reverdict_id ?? 'preview'} r={r} testId="wsp-run-reverdict-item" />
          ))}
        </ul>
      ) : null}
    </div>
  );
}
