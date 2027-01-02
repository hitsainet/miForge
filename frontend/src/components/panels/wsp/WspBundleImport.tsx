/**
 * Import a miWorkbench WSP bundle by its id (025 8.2, 2026-12-21; the twin of the MCP import tool).
 *
 * `POST /wsp/bundles/import` answers 202 with the bundle row and imports in the background, so
 * this polls `GET /wsp/bundles/{sha}` until the row reads `imported` or `failed`. The digest is
 * optional: left empty, miForge reads it from miWorkbench. miForge cannot list miWorkbench's
 * bundles, so the id is typed.
 */
import { barrierFnOf, barrierShapeText, bundleKindLabel } from './bundleKind';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { ApiFailure } from '@/api/errors';
import {
  fetchWspBundle,
  importWspBundle,
  measureDeviceText,
  type WspBundleDetail,
  type WspBundleImportAnswer,
} from '@/api/wsp';
import { Button } from '@/components/common/Button';
import { FailureNotice } from '@/components/common/FailureNotice';
import { Input } from '@/components/common/Field';

export const WSP_BUNDLE_IMPORT_OWNER = 'miworkbench';
export const WSP_BUNDLE_IMPORT_POLL_MS = 2000;
const SHA_RE = /^[0-9a-f]{64}$/;

type Status =
  | { readonly kind: 'idle' }
  | { readonly kind: 'importing'; readonly sha: string; readonly bundleId: string }
  | {
      readonly kind: 'imported';
      readonly sha: string;
      readonly bundleId: string;
      /** 034 (5.2): the bundle's kind, in words. */
      readonly kindLabel: string;
      /** 2026-12-27: where the parity check ran, in words; null when not recorded. */
      readonly parityDevice: string | null;
      /** 034-B (15.2): a barrier bundle's K, κ, δ and merge; null for any other kind. */
      readonly barrierShape: string | null;
    }
  | {
      readonly kind: 'failed';
      readonly sha: string;
      readonly bundleId: string;
      readonly failure: { readonly code: string; readonly message: string } | null;
    };

/** The import answer, or the detail read (which carries the manifest once imported). */
type BundleState = WspBundleImportAnswer & Partial<Pick<WspBundleDetail, 'manifest'>>;

function settle(row: BundleState): Status | null {
  if (row.import_status === 'imported')
    return {
      kind: 'imported',
      sha: row.bundle_sha256,
      bundleId: row.bundle_id,
      kindLabel: bundleKindLabel(row.bundle_kind),
      parityDevice: measureDeviceText(row.parity_device),
      barrierShape: barrierShapeText(barrierFnOf(row)),
    };
  if (row.import_status === 'failed')
    return {
      kind: 'failed',
      sha: row.bundle_sha256,
      bundleId: row.bundle_id,
      failure: row.import_failure ?? null,
    };
  return null;
}

export function WspBundleImport({
  onImported,
  pollMs = WSP_BUNDLE_IMPORT_POLL_MS,
}: {
  /** Called once when an import finishes as `imported` (the start form re-reads its bundles). */
  readonly onImported?: (sha: string) => void;
  readonly pollMs?: number;
}): ReactNode {
  const [bundleId, setBundleId] = useState('');
  const [sha, setSha] = useState('');
  const [busy, setBusy] = useState(false);
  const [refusal, setRefusal] = useState<ApiFailure | null>(null);
  const [status, setStatus] = useState<Status>({ kind: 'idle' });
  const onImportedRef = useRef(onImported);
  useEffect(() => {
    onImportedRef.current = onImported;
  }, [onImported]);

  const shaTyped = sha.trim().toLowerCase();
  const shaBad = shaTyped !== '' && !SHA_RE.test(shaTyped);

  useEffect(() => {
    if (status.kind !== 'importing') return;
    let cancelled = false;
    const timer = setTimeout(() => {
      void fetchWspBundle(status.sha).then((r) => {
        if (cancelled) return;
        if (!r.ok) {
          setRefusal(r.failure);
          setStatus({ ...status });
          return;
        }
        const next = settle(r.value);
        if (next === null) {
          setStatus({ ...status });
          return;
        }
        setStatus(next);
        if (next.kind === 'imported') onImportedRef.current?.(next.sha);
      });
    }, pollMs);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [status, pollMs]);

  const submit = async (): Promise<void> => {
    setBusy(true);
    setRefusal(null);
    const result = await importWspBundle({
      owner: WSP_BUNDLE_IMPORT_OWNER,
      bundle_id: bundleId.trim(),
      ...(shaTyped === '' ? {} : { bundle_sha256: shaTyped }),
    });
    setBusy(false);
    if (!result.ok) {
      setRefusal(result.failure);
      setStatus({ kind: 'idle' });
      return;
    }
    const row = result.value;
    const done = settle(row);
    if (done === null) {
      setStatus({ kind: 'importing', sha: row.bundle_sha256, bundleId: row.bundle_id });
      return;
    }
    setStatus(done);
    if (done.kind === 'imported') onImportedRef.current?.(done.sha);
  };

  return (
    <div className="mb-3 rounded-card border border-line p-card" data-testid="wsp-bundle-import">
      <h3 className="mb-2 font-medium">Import a bundle from miWorkbench</h3>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Bundle id (wsb_…)</span>
          <Input
            data-testid="wsp-bundle-import-id"
            entry="id-fallback"
            entryReason="miForge cannot list miWorkbench's bundles; copy the id from miWorkbench"
            value={bundleId}
            onChange={(e) => setBundleId(e.target.value)}
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Bundle digest (optional, 64 hex)</span>
          <Input
            data-testid="wsp-bundle-import-sha"
            entry="id-fallback"
            entryReason="optional: left empty, miForge reads the digest from miWorkbench"
            value={sha}
            onChange={(e) => setSha(e.target.value)}
          />
        </label>
      </div>
      {shaBad ? (
        <p className="mt-1 text-hint text-dim" data-testid="wsp-bundle-import-sha-bad">
          A digest is 64 lowercase hex characters.
        </p>
      ) : null}
      <div className="mt-2 flex items-center gap-2">
        <Button
          onClick={() => void submit()}
          disabled={busy || status.kind === 'importing' || bundleId.trim() === '' || shaBad}
          data-testid="wsp-bundle-import-submit"
        >
          {busy ? 'Asking…' : 'Import'}
        </Button>
        <span className="text-hint" data-testid="wsp-bundle-import-status">
          {status.kind === 'idle'
            ? ''
            : status.kind === 'importing'
              ? `Importing ${status.bundleId}…`
              : status.kind === 'imported'
                ? `Imported ${status.kindLabel} ${status.bundleId} (${status.sha.slice(0, 12)})${
                    status.barrierShape === null ? '' : `: ${status.barrierShape}`
                  }${
                    status.parityDevice === null ? '' : `; parity checked on ${status.parityDevice}`
                  }`
                : `Import of ${status.bundleId} failed`}
        </span>
      </div>
      {status.kind === 'failed' && status.failure !== null ? (
        <p className="mt-1 text-hint" data-testid="wsp-bundle-import-failure">
          {status.failure.code}: {status.failure.message}
        </p>
      ) : null}
      {refusal === null ? null : (
        <FailureNotice failure={refusal} surface="the bundle import" className="mt-2" />
      )}
    </div>
  );
}
