/**
 * Import a part (ENH-014 PW4; FR-PW4-12 and FR-PW4-13; sweep rows 19 and 22). Both routes had
 * MCP tools (`forge_import_part`, `forge_validate_part`) and the empty part index told the
 * operator to call `POST /api/v1/parts/import` by hand.
 *
 * **Validate first.** The dialog's first step sends the part's manifest (the export's
 * `midataworks.dataset-version/v1` document, pasted or chosen as a file) to `POST
 * /parts/validate`, and lists every failure by JSON Pointer and schema keyword. **Import** stays
 * off until the manifest validates, and an edit to it turns Import off again until the next
 * Validate. Validation writes nothing.
 *
 * **Import** sends exactly the acquisition fields `ImportRequest` takes: the path (`dir`, an
 * export directory on this host; `http`, an export id served by miDataworks; `hub` is listed by
 * the backend and refused by name, so it is not offered), the locator, the recorded source, an
 * external part's provenance, and whether to wait. Queued, it answers a job id to poll.
 */
import { useEffect, useState, type ReactNode } from 'react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Callout } from '@/components/common/Callout';
import { Field, Input, Select } from '@/components/common/Field';
import { FailureNotice } from '@/components/common/FailureNotice';
import { MonoId } from '@/components/common/MonoId';
import type { ApiFailure } from '@/api/errors';
import {
  PART_SOURCE_CONTRACT,
  PART_SOURCE_EXTERNAL,
  importPart,
  validatePart,
  type ManifestFailure,
  type PartImportBody,
  type PartImported,
  type PartManifestValid,
} from '@/api/packs';

export interface ImportPartDialogProps {
  readonly onImported: () => void;
  readonly onClose: () => void;
}

function failuresOf(failure: ApiFailure | null): readonly ManifestFailure[] {
  if (failure === null || failure.kind !== 'refusal') return [];
  const errors = failure.details['errors'];
  return Array.isArray(errors) ? (errors as ManifestFailure[]) : [];
}

function parseObject(text: string): Readonly<Record<string, unknown>> | string {
  try {
    const value: unknown = JSON.parse(text);
    if (value === null || typeof value !== 'object' || Array.isArray(value)) {
      return 'It is JSON, but not a JSON object.';
    }
    return value as Readonly<Record<string, unknown>>;
  } catch (cause) {
    return `It is not JSON (${cause instanceof Error ? cause.message : String(cause)}).`;
  }
}

export function ImportPartDialog({ onImported, onClose }: ImportPartDialogProps): ReactNode {
  const [manifestText, setManifestText] = useState('');
  const [valid, setValid] = useState<PartManifestValid | null>(null);
  const [validateFailure, setValidateFailure] = useState<ApiFailure | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  const [source, setSource] = useState('');
  const [locator, setLocator] = useState('');
  const [recordedSource, setRecordedSource] = useState(PART_SOURCE_CONTRACT);
  const [provenanceText, setProvenanceText] = useState('');
  const [wait, setWait] = useState(false);
  const [busy, setBusy] = useState(false);
  const [imported, setImported] = useState<PartImported | null>(null);
  const [importFailure, setImportFailure] = useState<ApiFailure | null>(null);

  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const editManifest = (text: string): void => {
    setManifestText(text);
    // Any edit makes the last answer stale: Import waits for the next Validate.
    setValid(null);
    setValidateFailure(null);
    setParseError(null);
  };

  const doValidate = async (): Promise<void> => {
    const manifest = parseObject(manifestText);
    if (typeof manifest === 'string') {
      setParseError(`The manifest was not sent. ${manifest}`);
      return;
    }
    setBusy(true);
    const result = await validatePart(manifest);
    setBusy(false);
    if (result.ok) {
      setValid(result.value);
      setValidateFailure(null);
    } else {
      setValid(null);
      setValidateFailure(result.failure);
    }
  };

  const external = recordedSource === PART_SOURCE_EXTERNAL;

  const doImport = async (): Promise<void> => {
    let provenance: Readonly<Record<string, unknown>> | undefined;
    if (external) {
      const parsed = parseObject(provenanceText);
      if (typeof parsed === 'string') {
        setParseError(`The external provenance was not sent. ${parsed}`);
        return;
      }
      provenance = parsed;
    }
    const body: PartImportBody = {
      source,
      locator: locator.trim(),
      recorded_source: recordedSource,
      ...(provenance === undefined ? {} : { external_provenance: provenance }),
      wait,
    };
    setBusy(true);
    const result = await importPart(body);
    setBusy(false);
    if (result.ok) {
      setImported(result.value);
      setImportFailure(null);
      onImported();
    } else {
      setImported(null);
      setImportFailure(result.failure);
    }
  };

  const canImport = valid !== null && !busy && source.length > 0 && locator.trim().length > 0;

  return (
    <Card className="mb-4" data-testid="import-part">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-heading">Import a part</div>
        <Button onClick={onClose}>Close this panel</Button>
      </div>

      <Field
        label="1. The part's manifest"
        hint="The export's midataworks.dataset-version/v1 document. Validate checks it with the same validator the import uses, and writes nothing."
      >
        {({ id, describedBy }) => (
          <>
            <textarea
              id={id}
              aria-describedby={describedBy}
              rows={6}
              value={manifestText}
              onChange={(event) => editManifest(event.target.value)}
              className="w-full rounded-control border border-line bg-panel px-3 py-2.5 font-mono text-ident"
              data-testid="import-part-manifest"
            />
            <input
              type="file"
              accept="application/json,.json"
              aria-label="Read the manifest from a file"
              className="mt-2 w-full text-hint"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file !== undefined) void file.text().then(editManifest);
              }}
              data-testid="import-part-manifest-file"
            />
          </>
        )}
      </Field>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <Button
          disabled={busy || manifestText.trim().length === 0}
          onClick={() => void doValidate()}
          data-testid="import-part-validate"
        >
          Validate the manifest
        </Button>
        {valid === null ? null : (
          <span className="text-hint text-dim" data-testid="import-part-valid">
            Valid: a {valid.part_kind} part
            {valid.rendered === null ? '' : ` (${valid.rendered})`}, splits{' '}
            {valid.splits.join(', ') || 'none'}.
          </span>
        )}
      </div>
      {parseError === null ? null : (
        <div role="alert" className="mt-2 text-hint text-red" data-testid="import-part-parse-error">
          {parseError}
        </div>
      )}
      {validateFailure === null ? null : (
        <>
          <FailureNotice failure={validateFailure} surface="the manifest" className="mt-2" />
          {failuresOf(validateFailure).length === 0 ? null : (
            <ul className="mt-2 stack-y-1 text-hint" data-testid="import-part-failures">
              {failuresOf(validateFailure).map((row, index) => (
                <li key={`${row.instance_path}-${row.schema_keyword}-${index}`}>
                  <MonoId value={row.instance_path || '<root>'} /> fails{' '}
                  <MonoId value={row.schema_keyword} />: {row.message}
                </li>
              ))}
            </ul>
          )}
        </>
      )}

      <div className="mt-4 text-heading">2. Where to import it from</div>
      <Field
        label="Path"
        hint="dir: an export directory on this host. http: an export id that miDataworks serves."
      >
        {({ id, describedBy }) => (
          <Select
            id={id}
            aria-describedby={describedBy}
            closedEnum="the import paths acquire.PATHS builds: dir and http"
            placeholder="Choose where the part comes from"
            options={[
              { value: 'dir', label: 'dir — an export directory on this host' },
              { value: 'http', label: 'http — an export served by miDataworks' },
            ]}
            value={source}
            onChange={(event) => setSource(event.target.value)}
            data-testid="import-part-source"
          />
        )}
      </Field>
      <Field label="Locator" hint="The export directory's path, or the export id.">
        {({ id, describedBy }) => (
          <Input
            id={id}
            aria-describedby={describedBy}
            value={locator}
            onChange={(event) => setLocator(event.target.value)}
            entry="id-fallback"
            entryReason="an export directory or export id is not listed by any route"
            data-testid="import-part-locator"
          />
        )}
      </Field>
      <Field
        label="Recorded source"
        hint="A miDataworks contract part, or external files whose provenance you state below."
      >
        {({ id, describedBy }) => (
          <Select
            id={id}
            aria-describedby={describedBy}
            closedEnum="the two recorded sources a part may have"
            placeholder="Choose the recorded source"
            options={[
              { value: PART_SOURCE_CONTRACT, label: 'A miDataworks contract part' },
              { value: PART_SOURCE_EXTERNAL, label: 'External files' },
            ]}
            value={recordedSource}
            onChange={(event) => setRecordedSource(event.target.value)}
            data-testid="import-part-recorded-source"
          />
        )}
      </Field>
      {external ? (
        <Field label="External provenance" hint="A JSON object: where the files came from.">
          {({ id, describedBy }) => (
            <textarea
              id={id}
              aria-describedby={describedBy}
              rows={3}
              value={provenanceText}
              onChange={(event) => setProvenanceText(event.target.value)}
              className="w-full rounded-control border border-line bg-panel px-3 py-2.5 font-mono text-ident"
              data-testid="import-part-provenance"
            />
          )}
        </Field>
      ) : null}
      <label className="mt-2 flex items-center gap-2 text-hint">
        <input
          type="checkbox"
          checked={wait}
          onChange={(event) => setWait(event.target.checked)}
          data-testid="import-part-wait"
        />
        Import now and wait, rather than queueing (for a small part)
      </label>
      <div className="mt-3">
        <Button
          variant="primary"
          disabled={!canImport}
          onClick={() => void doImport()}
          title={valid === null ? 'Validate the manifest first' : undefined}
          data-testid="import-part-start"
        >
          {busy ? 'Importing…' : 'Import the part'}
        </Button>
      </div>
      {importFailure === null ? null : (
        <FailureNotice failure={importFailure} surface="the part import" className="mt-2" />
      )}
      {imported === null ? null : 'job_id' in imported ? (
        <Callout
          tone="info"
          title="Import queued"
          className="mt-2"
          data-testid="import-part-queued"
        >
          Job <MonoId value={imported.job_id} />; the part appears in the index when it finishes.
        </Callout>
      ) : (
        <Callout tone="info" title="Part imported" className="mt-2" data-testid="import-part-done">
          <MonoId value={imported.part_id} /> ({imported.part_kind}),{' '}
          {imported.created ? 'new' : 'already present: the same manifest was imported before'}.
        </Callout>
      )}
    </Card>
  );
}
