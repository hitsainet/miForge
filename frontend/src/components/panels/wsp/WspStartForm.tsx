/**
 * Start a WSP run from the screen (ENH-014 PW4; FR-PW4-17, -18; PW4-D7, amending PF-22's
 * read-only WSP Runs screen under UI-MCP-PARITY). The twin of `forge_wsp_validate_run` and
 * `forge_wsp_start_run`, with the same check first:
 *
 * - pickers for the bundle (`GET /wsp/bundles`, imported only; the built-in protocol-test bundle
 *   only for `inspect`, which the backend requires, PW4-D1), the editor endpoint, kind and mode,
 *   and the primary held-out sets (the bundle manifest's `heldout_ref`); free text for the task;
 *   optional budgets and `caller_ref`;
 * - **Validate** sends the body to `POST /wsp/runs/validate` and shows the frozen request; any edit
 *   after it disables Start until the next Validate;
 * - **Start** sends exactly the last validated body to `POST /wsp/runs`, then opens the new run;
 * - **Start from this run** (the run page) prefills the form from that run's frozen `request`.
 *
 * The body is shown read-only under the form. The operator's start files no approval; an agent's
 * waits for `wsp_session`.
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Button } from '@/components/common/Button';
import { Card } from '@/components/common/Card';
import { FailureNotice } from '@/components/common/FailureNotice';
import { MonoId } from '@/components/common/MonoId';
import { Input, Select } from '@/components/common/Field';
import { Picker, type PickerListing } from '@/components/common/Picker';
import { useNavigation } from '@/contexts/NavigationContext';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';
import type { ApiFailure } from '@/api/errors';
import { listWspEndpoints, type WspEndpoint } from '@/api/wspEndpoints';
import {
  fetchWspBundle,
  fetchWspRun,
  listWspBundles,
  startWspRun,
  validateWspRun,
  type WspBundleRow,
  type WspValidation,
} from '@/api/wsp';

const KINDS = ['inspect', 'repair', 'create'] as const;
const MODES = ['session', 'program'] as const;
const BUDGET_KEYS = ['max_steps', 'forward_passes', 'tokens', 'time_s'] as const;
/** `wsp.protocol_test.BUILTIN_OWNER`: its bundle takes only an inspect run (PW4-D1). */
export const BUILTIN_OWNER = 'miforge';

export interface WspStartDraft {
  readonly bundleSha256: string;
  readonly endpointId: string;
  readonly kind: string;
  readonly mode: string;
  readonly task: string;
  readonly primarySets: readonly string[];
  readonly budgets: Readonly<Record<string, string>>;
  readonly callerRef: string;
}

export const EMPTY_START: WspStartDraft = {
  bundleSha256: '',
  endpointId: '',
  kind: 'repair',
  mode: 'session',
  task: '',
  primarySets: [],
  budgets: {},
  callerRef: '',
};

/** The start body the draft names, in the field order the MCP tool documents. */
export function startBody(
  draft: WspStartDraft,
  bundle: WspBundleRow | undefined,
): Readonly<Record<string, unknown>> {
  const budgets: Record<string, number> = {};
  for (const key of BUDGET_KEYS) {
    const raw = draft.budgets[key];
    if (raw !== undefined && raw.trim() !== '' && Number.isFinite(Number(raw))) {
      budgets[key] = Number(raw);
    }
  }
  return {
    bundle:
      bundle === undefined
        ? null
        : { owner: bundle.owner, bundle_id: bundle.bundle_id, bundle_sha256: bundle.bundle_sha256 },
    kind: draft.kind,
    mode: draft.mode,
    task: draft.task,
    endpoint_id: draft.endpointId,
    sensitivity: bundle?.sensitivity ?? null,
    primary_sets: [...draft.primarySets],
    ...(Object.keys(budgets).length > 0 ? { budgets } : {}),
    ...(draft.callerRef.trim() === '' ? {} : { caller_ref: draft.callerRef.trim() }),
  };
}

/**
 * A stored draft, or `null` when it is not one this form wrote (PW4-DEBT-1, train PW4 review:
 * the form's entries are kept in this browser like every other screen's, task 13.0's rule).
 */
export function decodeStartDraft(data: unknown): WspStartDraft | null {
  if (data === null || typeof data !== 'object' || Array.isArray(data)) return null;
  const d = data as Record<string, unknown>;
  const strings = ['bundleSha256', 'endpointId', 'kind', 'mode', 'task', 'callerRef'] as const;
  if (!strings.every((key) => typeof d[key] === 'string')) return null;
  const sets = d['primarySets'];
  if (!Array.isArray(sets) || !sets.every((s) => typeof s === 'string')) return null;
  const budgets = d['budgets'];
  if (budgets === null || typeof budgets !== 'object' || Array.isArray(budgets)) return null;
  const entries = Object.entries(budgets as Record<string, unknown>);
  if (
    !entries.every(
      ([key, value]) =>
        (BUDGET_KEYS as readonly string[]).includes(key) && typeof value === 'string',
    )
  ) {
    return null;
  }
  return {
    bundleSha256: d['bundleSha256'] as string,
    endpointId: d['endpointId'] as string,
    kind: d['kind'] as string,
    mode: d['mode'] as string,
    task: d['task'] as string,
    primarySets: sets as string[],
    budgets: Object.fromEntries(entries) as Record<string, string>,
    callerRef: d['callerRef'] as string,
  };
}

/** A run's frozen request as a draft (Start from this run). */
export function draftFromRequest(request: Readonly<Record<string, unknown>>): WspStartDraft {
  const bundle = (request['bundle'] ?? {}) as Record<string, unknown>;
  const endpoint = (request['endpoint'] ?? {}) as Record<string, unknown>;
  const budgets = (request['budgets'] ?? {}) as Record<string, unknown>;
  const str = (value: unknown): string => (typeof value === 'string' ? value : '');
  return {
    bundleSha256: str(bundle['bundle_sha256']),
    endpointId: str(request['endpoint_id']) || str(endpoint['id']),
    kind: str(request['kind']) || 'repair',
    mode: str(request['mode']) === 'program' ? 'program' : 'session',
    task: str(request['task']),
    primarySets: Array.isArray(request['primary_sets'])
      ? request['primary_sets'].filter((s): s is string => typeof s === 'string')
      : [],
    budgets: Object.fromEntries(
      BUDGET_KEYS.filter((k) => typeof budgets[k] === 'number').map((k) => [k, String(budgets[k])]),
    ),
    callerRef: str(request['caller_ref']),
  };
}

export function WspStartForm(): ReactNode {
  const navigation = useNavigation();
  const fromRun = navigation.params['from'] ?? null;
  const [bundles, setBundles] = useState<readonly WspBundleRow[]>([]);
  const [endpoints, setEndpoints] = useState<readonly WspEndpoint[]>([]);
  const [setsFor, setSetsFor] = useState<{
    readonly sha: string;
    readonly names: readonly string[];
  } | null>(null);
  const persisted = usePersistentState(DRAFT_KEYS.wspStart, EMPTY_START, {
    version: 1,
    decode: decodeStartDraft,
  });
  const draft = persisted.value;
  const setDraft = persisted.set;
  const [validated, setValidated] = useState<{
    readonly body: string;
    readonly answer: WspValidation;
  } | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [busy, setBusy] = useState(false);
  // Open when a run is copied, or when this browser kept an unfinished draft.
  const [open, setOpen] = useState(fromRun !== null || persisted.restoredAt !== null);

  useEffect(() => {
    if (!open) return;
    void listWspBundles().then((r) => {
      if (r.ok) setBundles(r.value.bundles.filter((b) => b.import_status === 'imported'));
    });
    void listWspEndpoints().then((r) => {
      if (r.ok) setEndpoints(r.value.endpoints);
    });
  }, [open]);

  useEffect(() => {
    if (fromRun === null) return;
    void fetchWspRun(fromRun).then((r) => {
      if (r.ok) setDraft(draftFromRequest(r.value.request));
      else setFailure(r.failure);
    });
  }, [fromRun, setDraft]);

  useEffect(() => {
    const sha = draft.bundleSha256;
    if (sha === '') return;
    void fetchWspBundle(sha).then((r) => {
      const names = r.ok ? (r.value.manifest?.heldout_ref?.sets ?? []).map((set) => set.name) : [];
      setSetsFor({ sha, names });
    });
  }, [draft.bundleSha256]);
  const sets = setsFor !== null && setsFor.sha === draft.bundleSha256 ? setsFor.names : [];

  const bundle = bundles.find((b) => b.bundle_sha256 === draft.bundleSha256);
  const offered = bundles.filter((b) => b.owner !== BUILTIN_OWNER || draft.kind === 'inspect');
  const bundleListing: PickerListing = {
    kind: 'ready',
    options: offered.map((b) => ({
      value: b.bundle_sha256,
      label: b.bundle_id,
      detail: `${b.owner} · ${b.model} layer ${b.layer} · ${b.sensitivity}`,
    })),
  };
  const endpointListing: PickerListing = {
    kind: 'ready',
    options: endpoints.map((ep) => ({
      value: ep.id,
      label: ep.id,
      detail: `${ep.locality} · ${ep.model}`,
    })),
  };
  const body = useMemo(() => startBody(draft, bundle), [draft, bundle]);
  const bodyText = JSON.stringify(body);
  const current = validated !== null && validated.body === bodyText;

  const edit = (change: Partial<WspStartDraft>): void => setDraft((d) => ({ ...d, ...change }));

  if (!open) {
    return (
      <div className="mb-4">
        <Button variant="primary" onClick={() => setOpen(true)} data-testid="wsp-start-open">
          Start a WSP run
        </Button>
      </div>
    );
  }

  const validate = async (): Promise<void> => {
    setBusy(true);
    const sent = bodyText;
    const result = await validateWspRun(body);
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      setValidated(null);
      return;
    }
    setFailure(null);
    setValidated({ body: sent, answer: result.value });
  };

  const start = async (): Promise<void> => {
    if (validated === null) return;
    setBusy(true);
    const result = await startWspRun(JSON.parse(validated.body) as Record<string, unknown>);
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      return;
    }
    persisted.clear();
    navigation.go('wsp-run', { runId: result.value.run_id });
  };

  return (
    <Card className="mb-4" data-testid="wsp-start-form">
      <h2 className="mb-2 font-medium">Start a WSP run</h2>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Kind</span>
          <Select
            closedEnum="the run contract's kind: inspect, repair, create"
            placeholder="Kind"
            options={KINDS.map((k) => ({ value: k, label: k }))}
            value={draft.kind}
            onChange={(e) => edit({ kind: e.target.value })}
            data-testid="wsp-start-kind"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Mode</span>
          <Select
            closedEnum="the run contract's start modes: session, program"
            placeholder="Mode"
            options={MODES.map((m) => ({ value: m, label: m }))}
            value={draft.mode}
            onChange={(e) => edit({ mode: e.target.value })}
            data-testid="wsp-start-mode"
          />
        </label>
        <div className="flex flex-col gap-1">
          <span className="text-hint text-dim">Bundle</span>
          <Picker
            value={draft.bundleSha256}
            onChange={(value) => edit({ bundleSha256: value, primarySets: [] })}
            listing={bundleListing}
            placeholder="Pick an imported bundle"
            empty="No bundle is imported. Import one from miWorkbench."
            surface="the bundle list"
            data-testid="wsp-start-bundle"
          />
          <span className="text-hint text-dim">
            The built-in protocol-test bundle takes only an inspect run.
          </span>
        </div>
        <div className="flex flex-col gap-1">
          <span className="text-hint text-dim">Editor endpoint</span>
          <Picker
            value={draft.endpointId}
            onChange={(value) => edit({ endpointId: value })}
            listing={endpointListing}
            placeholder="Pick an endpoint"
            empty="No editor endpoint is registered. Add one on Editor endpoints."
            surface="the endpoint list"
            data-testid="wsp-start-endpoint"
          />
        </div>
      </div>
      <fieldset className="mt-3" data-testid="wsp-start-sets">
        <legend className="text-hint text-dim">Primary held-out sets</legend>
        {sets.length === 0 ? (
          <span className="text-hint text-dim">Pick a bundle to list its held-out sets.</span>
        ) : (
          sets.map((name) => (
            <label key={name} className="mr-3 inline-flex items-center gap-1">
              <input
                type="checkbox"
                checked={draft.primarySets.includes(name)}
                onChange={(e) =>
                  edit({
                    primarySets: e.target.checked
                      ? [...draft.primarySets, name]
                      : draft.primarySets.filter((s) => s !== name),
                  })
                }
              />
              {name}
            </label>
          ))
        )}
      </fieldset>
      <label className="mt-3 flex flex-col gap-1">
        <span className="text-hint text-dim">Task</span>
        <textarea
          rows={3}
          value={draft.task}
          onChange={(e) => edit({ task: e.target.value })}
          data-testid="wsp-start-task"
        />
      </label>
      <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-5">
        {BUDGET_KEYS.map((key) => (
          <label key={key} className="flex flex-col gap-1">
            <span className="text-hint text-dim">{key} (optional)</span>
            <Input
              entry="number"
              inputMode="numeric"
              value={draft.budgets[key] ?? ''}
              onChange={(e) => edit({ budgets: { ...draft.budgets, [key]: e.target.value } })}
              data-testid={`wsp-start-budget-${key}`}
            />
          </label>
        ))}
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">caller_ref (optional)</span>
          <Input
            entry="new-name"
            value={draft.callerRef}
            onChange={(e) => edit({ callerRef: e.target.value })}
            data-testid="wsp-start-caller-ref"
          />
        </label>
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <Button disabled={busy} onClick={() => void validate()} data-testid="wsp-start-validate">
          Validate
        </Button>
        <Button
          variant="primary"
          disabled={busy || !current}
          onClick={() => void start()}
          title={current ? undefined : 'Validate this body first; any edit asks for a new Validate'}
          data-testid="wsp-start-submit"
        >
          Start the run
        </Button>
      </div>
      {failure === null ? null : (
        <FailureNotice failure={failure} surface="the WSP start" className="mt-3" />
      )}
      {validated === null ? null : (
        <div className="mt-3 text-hint" data-testid="wsp-start-validated">
          <div>
            Frozen request <MonoId value={validated.answer.request_sha256} /> ·{' '}
            {validated.answer.locality} · approval for an agent:{' '}
            {validated.answer.approval_action ?? 'none'} · sensitivity{' '}
            {validated.answer.sensitivity.value} (effective {validated.answer.sensitivity.effective}
            )
          </div>
          <div>Budgets: {JSON.stringify(validated.answer.budgets)}</div>
          {current ? null : <div className="text-red">The form changed after Validate.</div>}
        </div>
      )}
      <pre
        className="mt-3 max-h-64 overflow-auto whitespace-pre-wrap wrap-break-word text-hint"
        data-testid="wsp-start-body"
      >
        {JSON.stringify(body, null, 2)}
      </pre>
    </Card>
  );
}
