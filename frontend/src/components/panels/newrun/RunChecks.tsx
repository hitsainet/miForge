/**
 * New run's three checks that start nothing a definition depends on (ENH-014 PW4):
 *
 * - **Check a scoring provider** (FR-PW4-7, sweep row 26): `POST /providers/{name}/check`, one
 *   prompt to the picked provider. It answers the identity, capabilities and completion length;
 *   a provider that cannot be used is refused by name, which is the point of the check.
 * - **Check the signal source** (FR-PW4-8, row 45): `POST /signal-sources/preflight` with the
 *   source exactly as the definition would send it. `/runs/validate` does not call the
 *   preflight, so this is the only check of the source before a run is defined.
 * - **Acquire only (load check)** (FR-PW4-9, row 27; PW4-D9): F1's `POST /runs` with the
 *   acquisition fields only. It loads the model on a card under a lease and never trains it:
 *   the one answer to "does this model load on this card", since `/runs/validate` loads nothing.
 *
 * No request is sent until its button is pressed, and a button with nothing to check is off.
 */
import { useCallback, useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { Callout } from '@/components/common/Callout';
import { FailureNotice } from '@/components/common/FailureNotice';
import { Field } from '@/components/common/Field';
import { MonoId } from '@/components/common/MonoId';
import { Picker, type PickerOption } from '@/components/common/Picker';
import { useListing } from '@/hooks/useListing';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';
import type { ApiFailure } from '@/api/errors';
import {
  checkProvider,
  fetchProviders,
  type ProviderChecked,
  type ProviderListing,
} from '@/api/providers';
import { preflightSignalSource, type SourcePreflight } from '@/api/signalSources';
import { submitAcquisition, type AcquisitionSummary } from '@/api/runs';

function providerOptions(listing: ProviderListing): readonly PickerOption[] {
  return listing.providers.map((row) => ({
    value: row.name,
    label: row.name,
    detail: row.available
      ? `${row.kind}${row.model === null ? '' : ` · ${row.model}`}`
      : `unavailable: ${row.unavailable_reason ?? 'the registry gave no reason'}`,
  }));
}

export function ProviderCheck({
  load = fetchProviders,
}: {
  readonly load?: typeof fetchProviders;
}): ReactNode {
  const providers = useListing(load, providerOptions);
  // Kept in this browser like every other entry on New run (task 13.0's rule).
  const picked = usePersistentState<string>(DRAFT_KEYS.providerCheck, '', {
    version: 1,
    decode: (data) => (typeof data === 'string' ? data : null),
  });
  const name = picked.value;
  const [busy, setBusy] = useState(false);
  const [checked, setChecked] = useState<ProviderChecked | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);

  const act = async (): Promise<void> => {
    setBusy(true);
    const result = await checkProvider(name);
    setBusy(false);
    if (result.ok) {
      setFailure(null);
      setChecked(result.value);
    } else {
      setChecked(null);
      setFailure(result.failure);
    }
  };

  return (
    <Field
      label="Check a scoring provider"
      hint="Sends one short prompt to the provider and reports what answered. A provider that cannot be used is refused with the reason."
    >
      {({ id, describedBy }) => (
        <>
          <div className="flex flex-wrap items-start gap-2">
            <div className="min-w-0 flex-1">
              <Picker
                id={id}
                describedBy={describedBy}
                value={name}
                onChange={(next) => {
                  picked.set(next);
                  setChecked(null);
                  setFailure(null);
                }}
                listing={providers.listing}
                placeholder="Choose a provider"
                empty="No scoring provider is registered."
                surface="the provider list"
                data-testid="provider-check-select"
              />
            </div>
            <Button
              disabled={busy || name.length === 0}
              onClick={() => void act()}
              data-testid="provider-check"
            >
              {busy ? 'Checking…' : 'Check'}
            </Button>
          </div>
          {checked === null ? null : (
            <div className="mt-2 text-hint text-dim" data-testid="provider-check-result">
              <MonoId value={checked.name} /> answered as {checked.identity.kind}{' '}
              <MonoId value={checked.identity.model} />
              {checked.available ? '' : ' (reported unavailable)'}, with a{' '}
              {checked.completion_chars}-character completion. Capabilities:{' '}
              {checked.capabilities.length === 0
                ? 'none declared'
                : checked.capabilities.join(', ')}
              .
            </div>
          )}
          {failure === null ? null : (
            <FailureNotice
              failure={failure}
              surface={`the check of ${name}`}
              className="mt-2"
              data-testid="provider-check-failure"
            />
          )}
        </>
      )}
    </Field>
  );
}

export function SourceCheck({
  signalSource,
}: {
  /** The definition's `signal_source` as `buildBody` builds it, or undefined. */
  readonly signalSource: Readonly<Record<string, unknown>> | undefined;
}): ReactNode {
  const [busy, setBusy] = useState(false);
  const [resolved, setResolved] = useState<SourcePreflight | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);

  const act = useCallback(async (): Promise<void> => {
    if (signalSource === undefined) return;
    setBusy(true);
    const result = await preflightSignalSource(signalSource);
    setBusy(false);
    if (result.ok) {
      setFailure(null);
      setResolved(result.value);
    } else {
      setResolved(null);
      setFailure(result.failure);
    }
  }, [signalSource]);

  return (
    <div className="mt-2">
      <Button
        disabled={busy || signalSource === undefined}
        onClick={() => void act()}
        title="Resolve this source now: its parts, splits, selector and grader. Needs no GPU and starts nothing."
        data-testid="source-check"
      >
        {busy ? 'Checking…' : 'Check source'}
      </Button>
      {resolved === null ? null : (
        <div className="mt-2 text-hint text-dim" data-testid="source-check-result">
          <MonoId value={resolved.source} /> resolves: objective {resolved.objective}, batches of{' '}
          {resolved.batch_size}, {resolved.parts.length} part
          {resolved.parts.length === 1 ? '' : 's'}.
        </div>
      )}
      {failure === null ? null : (
        <FailureNotice
          failure={failure}
          surface="the source check"
          className="mt-2"
          data-testid="source-check-failure"
        />
      )}
    </div>
  );
}

export function AcquireOnly({
  body,
}: {
  /** `acquisitionBody(draft)`: the acquisition fields only. */
  readonly body: Readonly<Record<string, unknown>>;
}): ReactNode {
  const [busy, setBusy] = useState(false);
  const [summary, setSummary] = useState<AcquisitionSummary | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);

  const act = async (): Promise<void> => {
    setBusy(true);
    const result = await submitAcquisition(body);
    setBusy(false);
    if (result.ok) {
      setFailure(null);
      setSummary(result.value);
    } else {
      setSummary(null);
      setFailure(result.failure);
    }
  };

  return (
    <div data-testid="acquire-only">
      <div className="mb-1 text-heading">Acquire only (load check)</div>
      <div className="mb-2 text-hint text-dim">
        Loads the model above onto a card under a GPU lease and stops: nothing is trained. Use it to
        learn whether this model loads on this card; Check before committing loads nothing. It sends
        only the model source, the optimizer settings, the GPU request and the run identifier.
      </div>
      <Button disabled={busy} onClick={() => void act()} data-testid="acquire-only-start">
        {busy ? 'Loading…' : 'Load the model only'}
      </Button>
      {summary === null ? null : (
        <Callout
          tone="info"
          title="Load submitted"
          className="mt-2"
          data-testid="acquire-only-summary"
        >
          Run <MonoId value={summary.run_id} /> acquires by {summary.acquisition.mode}
          {summary.acquisition.source.architecture === null
            ? ''
            : ` (${summary.acquisition.source.architecture})`}{' '}
          on <MonoId value={summary.gpu.uuid ?? summary.gpu.request} />
          {summary.gpu.name === null ? '' : ` (${summary.gpu.name})`}; optimizer{' '}
          {summary.optimizer.name} at {summary.optimizer.state_precision}.
          {summary.acquisition.mode_available
            ? null
            : ` The mode is unavailable: ${summary.acquisition.mode_unavailable_reason ?? 'no reason given'}.`}
        </Callout>
      )}
      {failure === null ? null : (
        <FailureNotice
          failure={failure}
          surface="the load-only run"
          className="mt-2"
          data-testid="acquire-only-failure"
        />
      )}
    </div>
  );
}
