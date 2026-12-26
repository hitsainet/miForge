/**
 * Read-only records, each read on request and shown as text (operator rule 2026-11-29: every
 * operator capability is in both the UI and the MCP server). A record is one GET the MCP server
 * also serves; the operator opens the panel, fills any name it needs, and reads it. Nothing is
 * read until asked, so a screen that mounts this panel sends no extra request.
 */
import { useState, type ReactNode } from 'react';
import type { ApiResult } from '@/api/client';
import type { ApiFailure } from '@/api/errors';
import { Button } from './Button';
import { Card } from './Card';
import { FailureNotice } from './FailureNotice';
import { Input } from './Field';

export interface RecordParam {
  readonly name: string;
  readonly label: string;
  /** `number` for a step; `id-fallback` for a name this screen does not list. */
  readonly entry: 'number' | 'id-fallback';
  readonly reason?: string;
}

export interface RecordSpec {
  readonly key: string;
  readonly label: string;
  readonly params?: readonly RecordParam[];
  readonly load: (params: Readonly<Record<string, string>>) => Promise<ApiResult<unknown>>;
  /** Optional plain-language lines shown above the JSON (e.g. a checkpoint's source). */
  readonly summarize?: (value: unknown) => readonly string[];
}

type Shown =
  | { readonly ok: true; readonly text: string; readonly lines: readonly string[] }
  | { readonly ok: false; readonly failure: ApiFailure };

/** Every value rendered as text: the answer, as indented JSON. */
export function recordText(value: unknown): string {
  return JSON.stringify(value, null, 2) ?? String(value);
}

function RecordRow({
  spec,
  testId,
}: {
  readonly spec: RecordSpec;
  readonly testId: string;
}): ReactNode {
  const [values, setValues] = useState<Readonly<Record<string, string>>>({});
  const [shown, setShown] = useState<Shown | null>(null);
  const [busy, setBusy] = useState(false);
  const params = spec.params ?? [];
  const missing = params.some((p) => (values[p.name] ?? '').trim() === '');
  const rowId = `${testId}-${spec.key}`;

  const read = async (): Promise<void> => {
    setBusy(true);
    const trimmed: Record<string, string> = {};
    for (const p of params) trimmed[p.name] = (values[p.name] ?? '').trim();
    const result = await spec.load(trimmed);
    setShown(
      result.ok
        ? {
            ok: true,
            text: recordText(result.value),
            lines: spec.summarize?.(result.value) ?? [],
          }
        : { ok: false, failure: result.failure },
    );
    setBusy(false);
  };

  return (
    <li className="mb-3" data-testid={rowId}>
      <div className="flex flex-wrap items-end gap-2">
        <span className="font-medium">{spec.label}</span>
        {params.map((p) => (
          <label key={p.name} className="flex flex-col gap-1">
            <span className="text-hint text-dim">{p.label}</span>
            <Input
              data-testid={`${rowId}-${p.name}`}
              entry={p.entry}
              {...(p.entry === 'id-fallback' && p.reason !== undefined
                ? { entryReason: p.reason }
                : {})}
              {...(p.entry === 'number' ? { inputMode: 'numeric' as const } : {})}
              value={values[p.name] ?? ''}
              onChange={(e) => setValues({ ...values, [p.name]: e.target.value })}
            />
          </label>
        ))}
        <Button
          variant="ghost"
          disabled={busy || missing}
          onClick={() => void read()}
          data-testid={`${rowId}-read`}
        >
          {busy ? 'Reading…' : 'Read'}
        </Button>
      </div>
      {shown?.ok === true && shown.lines.length > 0 ? (
        <ul className="mt-2 text-hint" data-testid={`${rowId}-summary`}>
          {shown.lines.map((line, i) => (
            <li key={i}>{line}</li>
          ))}
        </ul>
      ) : null}
      {shown === null ? null : shown.ok ? (
        <pre
          className="mt-2 max-h-96 overflow-auto whitespace-pre-wrap break-all text-hint"
          data-testid={`${rowId}-text`}
        >
          {shown.text}
        </pre>
      ) : (
        <FailureNotice failure={shown.failure} surface={spec.label.toLowerCase()} />
      )}
    </li>
  );
}

export function RecordsPanel({
  title,
  records,
  testId,
}: {
  readonly title: string;
  readonly records: readonly RecordSpec[];
  readonly testId: string;
}): ReactNode {
  const [open, setOpen] = useState(false);
  return (
    <Card className="mb-4" data-testid={testId}>
      <div className="flex items-center justify-between gap-2">
        <h2 className="font-medium">{title}</h2>
        <Button variant="ghost" onClick={() => setOpen(!open)} data-testid={`${testId}-toggle`}>
          {open ? 'Hide' : 'Show'}
        </Button>
      </div>
      {open ? (
        <ul className="mt-2" data-testid={`${testId}-list`}>
          {records.map((spec) => (
            <RecordRow key={spec.key} spec={spec} testId={testId} />
          ))}
        </ul>
      ) : null}
    </Card>
  );
}
