/**
 * "Rebuild the index from disk" (2026-12-24, defect 2): `POST /api/v1/reindex`. Destructive, so
 * the button asks once more before it sends; the answer lists what was indexed per table and
 * every artifact or run the rebuild refused, with its code.
 */
import { useState } from 'react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { reindexAll, type ReindexResult } from '@/api/checkpoints';
import { describeFailure } from '@/api/errors';

export function ReindexPanel({ onDone }: { readonly onDone?: () => void }) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ReindexResult | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setFailure(null);
    const answer = await reindexAll();
    setBusy(false);
    setConfirming(false);
    if (answer.ok) {
      setResult(answer.value);
      onDone?.();
    } else {
      setResult(null);
      setFailure(describeFailure(answer.failure));
    }
  };

  return (
    <Card>
      <h3 className="text-sm font-semibold">Rebuild the index from disk</h3>
      <p className="text-xs">
        Replaces every checkpoint and adapter row with what the manifests under the checkpoint root
        say, and rebuilds steps, batches and scores from the run logs. A row with no artifact on
        disk does not come back.
      </p>
      {confirming ? (
        <div className="flex gap-2">
          <Button disabled={busy} onClick={() => void run()} data-testid="reindex-confirm">
            Replace the index now
          </Button>
          <Button disabled={busy} onClick={() => setConfirming(false)}>
            Keep the index
          </Button>
        </div>
      ) : (
        <Button onClick={() => setConfirming(true)} data-testid="reindex-start">
          Reindex…
        </Button>
      )}
      {failure === null ? null : <p role="alert">{failure}</p>}
      {result === null ? null : (
        <div role="status" data-testid="reindex-result" className="text-xs">
          <p>
            Indexed from <code>{result.root}</code>:{' '}
            {Object.entries(result.indexed)
              .map(([table, count]) => `${table} ${count}`)
              .join(', ')}
            .
          </p>
          {result.refused.length === 0 ? (
            <p>Nothing refused.</p>
          ) : (
            <ul aria-label="Refused">
              {result.refused.map((r) => (
                <li key={`${r.item}:${r.code}`}>
                  <code>{r.item}</code> — {r.code}: {r.message}
                </li>
              ))}
            </ul>
          )}
          {result.anomalies.length === 0 ? null : (
            <ul aria-label="Anomalies">
              {result.anomalies.map((a) => (
                <li key={`${a.name}:${a.anomaly}`}>
                  <code>{a.name}</code> — {a.anomaly}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </Card>
  );
}
