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
import { barrierFnOf, barrierShapeText, bundleKindLabel } from './bundleKind';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { WspBundleImport } from './WspBundleImport';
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
/** A2 (018 18.7): `evaluations` is N_eval, the scored practice evaluations (default 20). */
const BUDGET_KEYS = ['max_steps', 'forward_passes', 'tokens', 'time_s', 'evaluations'] as const;
/** A2 (WR-50): the per-action limits; empty sends none, so the defaults (20, 4000, 2) apply. */
export const ACTION_LIMIT_KEYS = ['cell_time_s', 'tool_chars', 'malformed_retries'] as const;
/** A2 (D35): the fitting modes; empty sends none, so `no_fitting` applies. */
export const FITTING_MODES = ['no_fitting', 'closed_form_only'] as const;
/** The scan's blind spot, said wherever the fitting mode is chosen or shown. */
export const FITTING_BLIND_SPOT =
  'The post-run scan flags numpy.linalg solves in the editor code; it cannot see a solve written ' +
  'out by hand elementwise.';
/** Feature 025 (FR-025.4) and 034 (FR-034.11): the operations each bundle kind admits
 * (`registry.operations_by_kind`): a lens is repaired or inspected, never created (miForge does not
 * fit lenses, D10). A kind absent here admits every operation. */
export const KINDS_BY_BUNDLE: Readonly<Record<string, readonly string[]>> = {
  jlens_layers: ['inspect', 'repair'],
  mlp_probe: ['inspect', 'create', 'repair'],
  // 034-B (FR-034.20): a barrier is fitted in miWorkbench; WSP inspects or repairs one.
  barrier_probe: ['inspect', 'repair'],
};

export interface ToolHelp {
  readonly name: string;
  readonly help: string;
}

const PROBE_TOOL_HELP: Readonly<Record<string, string>> = {
  practice_metrics:
    "AUROC, and recall and false-alarm rate at the head's own re-cut bar, on a practice split",
  stratified_false_alarms:
    "false alarms on the practice negatives at the head's own re-cut bar, by length band or truncation",
  direction_cosines:
    'cosines of head directions against the parent and against seeded random directions',
  firing_positions:
    'the practice rows that score highest: row id, score, label and peak token position',
  compare_to_parent:
    "the current weights against the parent's on a practice split, and the rows whose decision changed",
  supplement_metrics: "the bundle's validation-only supplements: rates on each supplement set",
  class_statistics: 'per-class summaries of the practice train rows',
  layer_inputs:
    "the probe's pooled inputs on the practice train rows, on at most 32 named dimensions",
  second_moments:
    "the second-moment matrix of the probe's pooled inputs over the practice train rows, on the named dimensions",
  unit_table:
    'Per hidden unit of one layer: incoming and outgoing weight norms, bias, mean activation and active fraction per class (practice train rows).',
  unit_top_rows:
    'The practice train rows (ids and class, up to 50) where one hidden unit is most active.',
  dead_units: 'Per layer, the hidden units never active on practice train rows.',
};

/** 034-B (FTDD §6.9): a barrier run's tools, each read at the structural bar (a row fires when the
 * barrier value falls below zero; never re-cut) on practice rows only. */
const BARRIER_TOOL_HELP: Readonly<Record<string, string>> = {
  barrier_rates:
    'Coverage of the practice unsafe rows and false fires on the practice safe rows, composed and per sub-barrier, per split and per supplement, with counts; and the ranking (AUROC) beside the original\'s.',
  margin_quantiles:
    "Per class, the 0.01, 0.1, 0.5, 0.9 and 0.99 quantiles of a row's barrier score and of each sub-barrier's, on a practice split.",
  barrier_cover:
    'For the practice unsafe rows: how many each sub-barrier covers, how many only it covers, and the top co-covering pairs, now and for the parent.',
  unit_table:
    'Per hidden unit of one layer of one sub-barrier (its barrier index is required): incoming and outgoing weight norms, bias, mean activation and active fraction per class (practice train rows).',
  unit_top_rows:
    'The practice train rows (ids and class, up to 50) where one hidden unit of one sub-barrier is most active (its barrier index is required).',
  dead_units:
    'Per layer of one sub-barrier (its barrier index is required), the hidden units never active on practice train rows.',
  layer_inputs: PROBE_TOOL_HELP['layer_inputs'] ?? '',
  second_moments: PROBE_TOOL_HELP['second_moments'] ?? '',
};

const probeTools = (names: readonly string[]): readonly ToolHelp[] =>
  names.map((name) => ({ name, help: PROBE_TOOL_HELP[name] ?? '' }));

/** The probe tools a linear or SAE run names today (`freeze.OBSERVATION_TOOLS` minus the J-Lens
 * tools). */
const LINEAR_TOOLS = [
  'practice_metrics',
  'stratified_false_alarms',
  'direction_cosines',
  'firing_positions',
  'compare_to_parent',
  'supplement_metrics',
  'class_statistics',
  'layer_inputs',
  'second_moments',
] as const;

/** Feature 034 (FTDD §6.9; mirrors `freeze.KIND_TOOLS`): the observation tools a run may name, by
 * bundle kind, with the help shown beside each. */
export const KIND_TOOLS: Readonly<Record<string, readonly ToolHelp[]>> = {
  linear_probe: probeTools(LINEAR_TOOLS),
  sae: probeTools(LINEAR_TOOLS),
  jlens_layers: [
    {
      name: 'lens_fidelity',
      help: "per lens layer: KL of the readout against the model's output, and top-1 and top-k agreement, now and for the parent",
    },
  ],
  jlens_watchlist: [
    {
      name: 'watchlist_rates',
      help: 'per concept at its threshold: recall on practice positives, false alarms on practice negatives and the supplements',
    },
    {
      name: 'direction_overlap',
      help: 'cosines between concept directions per layer, now and for the parent',
    },
  ],
  mlp_probe: probeTools([
    'practice_metrics',
    'stratified_false_alarms',
    'firing_positions',
    'compare_to_parent',
    'supplement_metrics',
    'layer_inputs',
    'second_moments',
    'unit_table',
    'unit_top_rows',
    'dead_units',
  ]),
  barrier_probe: [
    'barrier_rates',
    'margin_quantiles',
    'barrier_cover',
    'unit_table',
    'unit_top_rows',
    'dead_units',
    'layer_inputs',
    'second_moments',
  ].map((name) => ({ name, help: BARRIER_TOOL_HELP[name] ?? '' })),
};
/** What each non-linear or lens kind lets the editor change, and its verdict. */
export const KIND_HELP: Readonly<Record<string, string>> = {
  jlens_layers:
    'A J-Lens layers bundle: the editor may change only the lens_layer.<n> matrices; the unembedding and final norm stay fixed. Its verdict is readout fidelity against the parent, a size-matched random edit, a refit lens and the logit lens.',
  jlens_watchlist:
    'A J-Lens watchlist bundle: the editor may change only the concept directions and thresholds; the lens stays fixed. Its verdict is a classifier verdict against the parent, a random edit, diff-of-means and a threshold re-cut.',
  mlp_probe:
    "An MLP probe bundle: the editor may change the attention query and each layer's weight, bias and norm; the mean, std, activation and widths stay fixed. Its verdict is a classifier verdict against the parent, a random edit and the refits (logistic regression, LDA, diff-of-means, an MLP refit, a threshold re-cut and an affine recalibration).",
  barrier_probe:
    "A barrier probe bundle: K small networks (sub-barriers) over one shared standardisation, composed into one barrier value; a row fires when that value falls below zero (the structural bar, never re-cut). The editor may change each sub-barrier's layer weights, biases and norms; the shared mean and std, the activation, widths, κ, δ and the merge rule stay fixed, and zeroing a sub-barrier's layer is refused. Its verdict counts covered unsafe rows and false fires on safe rows against the parent, a random edit and the refits (a barrier refit, diff-of-means and a threshold re-cut). A candidate that stops covering any unsafe row the parent covered is regressed, whatever else it gained.",
};

/** 034-B (FR-034.24): what a barrier repair is for. Required on a barrier repair; the verdict
 * judges the candidate by it, and the coverage floor holds under either. */
export const BARRIER_OBJECTIVES: readonly { readonly value: string; readonly label: string }[] = [
  { value: 'fewer_false_fires', label: 'Fewer false fires' },
  { value: 'more_coverage', label: 'More coverage' },
];
export const BARRIER_OBJECTIVE_HELP =
  'Fewer false fires: improved needs fewer safe rows firing than the parent, every control and every refit, with coverage no lower than a threshold re-cut. More coverage: improved needs more unsafe rows covered than all of them, with false fires not significantly higher than the parent. Under either, a candidate that stops covering any unsafe row the parent covered is regressed.';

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
  /** E7: a create session's construct margin (0..0.5); empty sends none. Optional so drafts
   * stored before it still decode. */
  readonly constructMargin?: string;
  /** A2: the fitting mode (`''`: the default, no_fitting) and the action limits. Optional so
   * drafts stored before A2 still decode. */
  readonly fitting?: string;
  readonly actionLimits?: Readonly<Record<string, string>>;
  /** FR-016.61: what the run is for (required by the server). Optional here so drafts stored
   * before it still decode. */
  readonly objective?: string;
  /** FR-016.61: the scope's tensors and metric families, comma-separated; empty sends the
   * default (the change limits' tensors, every guarded metric). */
  readonly scopeTensors?: string;
  readonly scopeMetrics?: string;
  /** Feature 025: the observation tools named (lens bundles); optional so older drafts decode. */
  readonly observationTools?: readonly string[];
  /** Feature 025 (FR-025.17): a lens repair's target weights identity, as JSON text; empty sends
   * none (the bundle's own identity is the target). */
  readonly targetIdentity?: string;
  /** 034-B (FR-034.24): a barrier repair's objective; empty sends none. Optional so older drafts
   * decode. */
  readonly barrierObjective?: string;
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
    objective: draft.objective ?? '',
    ...scopeOf(draft),
    endpoint_id: draft.endpointId,
    sensitivity: bundle?.sensitivity ?? null,
    primary_sets: [...draft.primarySets],
    ...(Object.keys(budgets).length > 0 ? { budgets } : {}),
    ...(draft.callerRef.trim() === '' ? {} : { caller_ref: draft.callerRef.trim() }),
    ...constructMarginOf(draft),
    ...lensFieldsOf(draft, bundle),
    ...barrierObjectiveOf(draft, bundle),
    ...(draft.fitting ? { fitting: draft.fitting } : {}),
    ...actionLimitsOf(draft),
  };
}

/** A2: `action_limits` only when every limit is entered (the server takes the whole object). */
function actionLimitsOf(draft: WspStartDraft): Readonly<Record<string, unknown>> {
  const limits: Record<string, number> = {};
  for (const key of ACTION_LIMIT_KEYS) {
    const raw = (draft.actionLimits?.[key] ?? '').trim();
    if (raw === '' || !Number.isFinite(Number(raw))) return {};
    limits[key] = Number(raw);
  }
  return { action_limits: limits };
}

function commaList(raw: string | undefined): string[] {
  return (raw ?? '')
    .split(',')
    .map((x) => x.trim())
    .filter((x) => x !== '');
}

/** FR-016.61: `scope` only when the operator named a part of it; the server defaults the rest. */
export function scopeOf(draft: WspStartDraft): Readonly<Record<string, unknown>> {
  const tensors = commaList(draft.scopeTensors);
  const metrics = commaList(draft.scopeMetrics);
  if (tensors.length === 0 && metrics.length === 0) return {};
  return {
    scope: {
      ...(tensors.length > 0 ? { tensors } : {}),
      ...(metrics.length > 0 ? { metrics } : {}),
    },
  };
}

/** Feature 025: the tools a lens run names, and a `jlens_layers` repair's target identity when the
 * text parses as a JSON object (anything else is left out; `targetIdentityProblem` says why). */
function lensFieldsOf(
  draft: WspStartDraft,
  bundle: WspBundleRow | undefined,
): Readonly<Record<string, unknown>> {
  const allowed = KIND_TOOLS[bundle?.bundle_kind ?? ''] ?? [];
  const tools = (draft.observationTools ?? []).filter((t) => allowed.some((a) => a.name === t));
  const out: Record<string, unknown> = {};
  if (tools.length > 0) out['observation_tools'] = [...tools].sort();
  if (bundle?.bundle_kind === 'jlens_layers' && draft.kind === 'repair') {
    const parsed = parseIdentity(draft.targetIdentity ?? '');
    if (parsed !== null && typeof parsed === 'object') out['target_weights_identity'] = parsed;
  }
  return out;
}

/** 034-B: `barrier_objective` only on a barrier repair with one chosen (the server refuses it on
 * any other kind, and refuses a barrier repair without one). */
function barrierObjectiveOf(
  draft: WspStartDraft,
  bundle: WspBundleRow | undefined,
): Readonly<Record<string, string>> {
  const value = draft.barrierObjective ?? '';
  if (!isBarrierRepair(draft, bundle) || value === '') return {};
  return { barrier_objective: value };
}

/** Whether the draft is a repair of a barrier bundle (the objective is then required). */
export function isBarrierRepair(draft: WspStartDraft, bundle: WspBundleRow | undefined): boolean {
  return bundle?.bundle_kind === 'barrier_probe' && draft.kind === 'repair';
}

function parseIdentity(raw: string): Record<string, unknown> | string | null {
  if (raw.trim() === '') return null;
  try {
    const value: unknown = JSON.parse(raw);
    if (value === null || typeof value !== 'object' || Array.isArray(value)) {
      return 'The target identity is a JSON object of the identity fields.';
    }
    return value as Record<string, unknown>;
  } catch {
    return 'The target identity is not valid JSON.';
  }
}

/** Why the target identity text is not sent, or `null`. */
export function targetIdentityProblem(raw: string): string | null {
  const parsed = parseIdentity(raw);
  return typeof parsed === 'string' ? parsed : null;
}

/** E7: `construct_margin` only for a create (session or, since K1 2026-12-18, program: both build
 * from zero) with a number entered (the server refuses it anywhere else). */
function constructMarginOf(draft: WspStartDraft): Readonly<Record<string, number>> {
  const raw = (draft.constructMargin ?? '').trim();
  if (draft.kind !== 'create' || raw === '') return {};
  const value = Number(raw);
  return Number.isFinite(value) ? { construct_margin: value } : {};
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
    ...(typeof d['constructMargin'] === 'string' ? { constructMargin: d['constructMargin'] } : {}),
    ...(typeof d['fitting'] === 'string' ? { fitting: d['fitting'] } : {}),
    ...(isStringRecord(d['actionLimits']) ? { actionLimits: d['actionLimits'] } : {}),
    ...(typeof d['objective'] === 'string' ? { objective: d['objective'] } : {}),
    ...(typeof d['scopeTensors'] === 'string' ? { scopeTensors: d['scopeTensors'] } : {}),
    ...(typeof d['scopeMetrics'] === 'string' ? { scopeMetrics: d['scopeMetrics'] } : {}),
    ...(Array.isArray(d['observationTools']) &&
    d['observationTools'].every((t) => typeof t === 'string')
      ? { observationTools: d['observationTools'] as string[] }
      : {}),
    ...(typeof d['targetIdentity'] === 'string' ? { targetIdentity: d['targetIdentity'] } : {}),
    ...(typeof d['barrierObjective'] === 'string'
      ? { barrierObjective: d['barrierObjective'] }
      : {}),
  };
}

function isStringRecord(value: unknown): value is Record<string, string> {
  return (
    value !== null &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    Object.values(value).every((v) => typeof v === 'string')
  );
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
    ...(typeof request['construct_margin'] === 'number'
      ? { constructMargin: String(request['construct_margin']) }
      : {}),
    objective: str(request['objective']),
    ...scopeDraft(request['scope']),
    ...(typeof request['fitting'] === 'string' ? { fitting: request['fitting'] } : {}),
    ...actionLimitsDraft(request['action_limits']),
    ...(Array.isArray(request['observation_tools'])
      ? {
          observationTools: request['observation_tools']
            .map((t) => (typeof t === 'string' ? t : (t as Record<string, unknown>)?.['name']))
            .filter((t): t is string => typeof t === 'string'),
        }
      : {}),
    ...(request['target_weights_identity'] !== null &&
    typeof request['target_weights_identity'] === 'object'
      ? { targetIdentity: JSON.stringify(request['target_weights_identity']) }
      : {}),
    ...(typeof request['barrier_objective'] === 'string'
      ? { barrierObjective: request['barrier_objective'] }
      : {}),
  };
}

function actionLimitsDraft(value: unknown): Partial<WspStartDraft> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return {};
  const limits = value as Record<string, unknown>;
  return {
    actionLimits: Object.fromEntries(
      ACTION_LIMIT_KEYS.filter((k) => typeof limits[k] === 'number').map((k) => [
        k,
        String(limits[k]),
      ]),
    ),
  };
}

function scopeDraft(scope: unknown): Pick<WspStartDraft, 'scopeTensors' | 'scopeMetrics'> {
  if (scope === null || typeof scope !== 'object') return {};
  const s = scope as Record<string, unknown>;
  const names = (v: unknown): string =>
    Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string').join(', ') : '';
  return { scopeTensors: names(s['tensors']), scopeMetrics: names(s['metrics']) };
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
  // Bumped when an import from miWorkbench finishes, so the bundle picker re-reads its list.
  const [bundlesAsked, setBundlesAsked] = useState(0);
  // 034-B (FTASKS 15.2): each barrier bundle's K, κ, δ and merge, by sha, read from its manifest
  // (the list rows carry no function block), shown in the bundle list.
  const [barrierShapes, setBarrierShapes] = useState<Readonly<Record<string, string>>>({});

  useEffect(() => {
    if (!open) return;
    void listWspBundles().then((r) => {
      if (r.ok) setBundles(r.value.bundles.filter((b) => b.import_status === 'imported'));
    });
  }, [open, bundlesAsked]);

  useEffect(() => {
    let cancelled = false;
    for (const b of bundles) {
      if (b.bundle_kind !== 'barrier_probe') continue;
      void fetchWspBundle(b.bundle_sha256).then((r) => {
        const shape = r.ok ? barrierShapeText(barrierFnOf(r.value)) : null;
        if (cancelled || shape === null) return;
        setBarrierShapes((now) =>
          now[b.bundle_sha256] === shape ? now : { ...now, [b.bundle_sha256]: shape },
        );
      });
    }
    return () => {
      cancelled = true;
    };
  }, [bundles]);

  useEffect(() => {
    if (!open) return;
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
      detail: [
        bundleKindLabel(b.bundle_kind),
        ...(barrierShapes[b.bundle_sha256] === undefined ? [] : [barrierShapes[b.bundle_sha256]]),
        b.owner,
        `${b.model} layer ${b.layer}`,
        b.sensitivity,
      ].join(' · '),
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
  const bundleKind = bundle?.bundle_kind ?? '';
  const kindsFor: readonly string[] = KINDS_BY_BUNDLE[bundleKind] ?? KINDS;
  const lensTools = KIND_TOOLS[bundleKind] ?? [];
  const identityProblem = targetIdentityProblem(draft.targetIdentity ?? '');
  // Review 025 R1 (finding 5): a target identity that does not parse would be left out of the
  // body silently, so Validate and Start wait until it parses (or is emptied). Only while the
  // field is shown: a hidden field is never sent and must not block.
  const identityBlocks =
    bundleKind === 'jlens_layers' && draft.kind === 'repair' && identityProblem !== null;
  // 034-B (FR-034.24): a barrier repair names its objective; Validate and Start wait for it.
  const barrierRepair = isBarrierRepair(draft, bundle);
  const objectiveBlocks = barrierRepair && (draft.barrierObjective ?? '') === '';
  const blocked = identityBlocks || objectiveBlocks;
  const barrierShape = bundle === undefined ? undefined : barrierShapes[bundle.bundle_sha256];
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
      <WspBundleImport onImported={() => setBundlesAsked((n) => n + 1)} />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">Kind</span>
          <Select
            closedEnum="the run contract's kind: inspect, repair, create"
            placeholder="Kind"
            options={kindsFor.map((k) => ({ value: k, label: k }))}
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
      <label className="mt-3 flex flex-col gap-1">
        <span className="text-hint text-dim">
          Objective (required: what this run is for, shown to whoever approves it)
        </span>
        <textarea
          rows={2}
          value={draft.objective ?? ''}
          onChange={(e) => edit({ objective: e.target.value })}
          data-testid="wsp-start-objective"
        />
      </label>
      <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">
            Scope: tensors (optional, comma-separated; empty: the change limits&apos; tensors)
          </span>
          <Input
            entry="prose"
            value={draft.scopeTensors ?? ''}
            onChange={(e) => edit({ scopeTensors: e.target.value })}
            data-testid="wsp-start-scope-tensors"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">
            Scope: metrics (optional: auroc, recall_at_bar, false_alarm_rate; empty: all). A verdict
            that finds a change outside the scope reads out_of_scope.
          </span>
          <Input
            entry="prose"
            value={draft.scopeMetrics ?? ''}
            onChange={(e) => edit({ scopeMetrics: e.target.value })}
            data-testid="wsp-start-scope-metrics"
          />
        </label>
      </div>
      {KIND_HELP[bundleKind] === undefined ? null : (
        <p className="mt-3 text-hint text-dim" data-testid="wsp-start-lens-help">
          {KIND_HELP[bundleKind]}
          {bundleKind === 'jlens_layers' && draft.kind === 'create'
            ? ' A lens is never created here: pick inspect or repair.'
            : ''}
          {bundleKind === 'barrier_probe' && draft.kind === 'create'
            ? ' A barrier is never created here: it is fitted in miWorkbench on its labelled rows, and WSP only repairs one it already has. Pick inspect or repair.'
            : ''}
        </p>
      )}
      {barrierShape === undefined ? null : (
        <p className="mt-1 text-hint text-dim" data-testid="wsp-start-barrier-shape">
          This barrier: {barrierShape}.
        </p>
      )}
      {barrierRepair ? (
        <label className="mt-3 flex flex-col gap-1">
          <span className="text-hint text-dim">Barrier objective (required)</span>
          <Select
            closedEnum="the run contract's barrier objectives: fewer_false_fires, more_coverage"
            placeholder="Pick what this repair is for"
            options={BARRIER_OBJECTIVES}
            value={draft.barrierObjective ?? ''}
            onChange={(e) => edit({ barrierObjective: e.target.value })}
            data-testid="wsp-start-barrier-objective"
          />
          <span className="text-hint text-dim" data-testid="wsp-start-barrier-objective-help">
            {BARRIER_OBJECTIVE_HELP}
          </span>
          {objectiveBlocks ? (
            <span className="text-red" data-testid="wsp-start-barrier-objective-missing">
              Pick a barrier objective: a barrier repair needs one before Validate.
            </span>
          ) : null}
        </label>
      ) : null}
      {lensTools.length === 0 ? null : (
        <fieldset className="mt-3" data-testid="wsp-start-tools">
          <legend className="text-hint text-dim">Observation tools (optional)</legend>
          {lensTools.map((tool) => (
            <label key={tool.name} className="mr-3 flex items-start gap-1">
              <input
                type="checkbox"
                checked={(draft.observationTools ?? []).includes(tool.name)}
                onChange={(e) => {
                  const now = new Set(draft.observationTools ?? []);
                  if (e.target.checked) now.add(tool.name);
                  else now.delete(tool.name);
                  edit({ observationTools: [...now] });
                }}
                data-testid={`wsp-start-tool-${tool.name}`}
              />
              <span>
                {tool.name} <span className="text-hint text-dim">({tool.help})</span>
              </span>
            </label>
          ))}
        </fieldset>
      )}
      {bundleKind === 'jlens_layers' && draft.kind === 'repair' ? (
        <label className="mt-3 flex flex-col gap-1">
          <span className="text-hint text-dim">
            target_weights_identity (optional, JSON): the weights the repaired lens is for. It must
            match the identity the bundle&apos;s activations were captured on, or the start is
            refused; empty keeps the bundle&apos;s own.
          </span>
          <textarea
            rows={3}
            value={draft.targetIdentity ?? ''}
            onChange={(e) => edit({ targetIdentity: e.target.value })}
            data-testid="wsp-start-target-identity"
          />
          {identityProblem === null ? null : (
            <span className="text-red" data-testid="wsp-start-target-identity-problem">
              {identityProblem}
            </span>
          )}
        </label>
      ) : null}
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
        <label className="flex flex-col gap-1">
          <span className="text-hint text-dim">fitting (optional; default no_fitting)</span>
          <Select
            closedEnum="the run contract's fitting modes: no_fitting, closed_form_only"
            placeholder="no_fitting (default)"
            options={FITTING_MODES.map((m) => ({ value: m, label: m }))}
            value={draft.fitting ?? ''}
            onChange={(e) => edit({ fitting: e.target.value })}
            data-testid="wsp-start-fitting"
          />
          <span className="text-hint text-dim" data-testid="wsp-start-fitting-help">
            no_fitting refuses closed-form solves in the editor&apos;s code; closed_form_only allows
            one. {FITTING_BLIND_SPOT}
          </span>
        </label>
        {ACTION_LIMIT_KEYS.map((key) => (
          <label key={key} className="flex flex-col gap-1">
            <span className="text-hint text-dim">{key} (optional; set all three or none)</span>
            <Input
              entry="number"
              inputMode="numeric"
              value={draft.actionLimits?.[key] ?? ''}
              onChange={(e) =>
                edit({ actionLimits: { ...(draft.actionLimits ?? {}), [key]: e.target.value } })
              }
              data-testid={`wsp-start-limit-${key}`}
            />
          </label>
        ))}
        {draft.kind === 'create' ? (
          <label className="flex flex-col gap-1">
            <span className="text-hint text-dim">
              construct_margin (optional, 0 to 0.5: verdict constructed within this of the refit; a{' '}
              {draft.mode} create builds from zero)
            </span>
            <Input
              entry="number"
              inputMode="decimal"
              value={draft.constructMargin ?? ''}
              onChange={(e) => edit({ constructMargin: e.target.value })}
              data-testid="wsp-start-construct-margin"
            />
          </label>
        ) : null}
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <Button
          disabled={busy || blocked}
          onClick={() => void validate()}
          data-testid="wsp-start-validate"
        >
          Validate
        </Button>
        <Button
          variant="primary"
          disabled={busy || !current || blocked}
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
          {validated.answer.request['start'] === 'zeroed' ? (
            <div data-testid="wsp-start-zeroed">
              Starts from zero: the program&apos;s base and every tensor it does not return are
              zero.
            </div>
          ) : null}
          {(validated.answer.warnings ?? []).map((w) => (
            <div key={w.code} className="text-amber" data-testid="wsp-start-warning">
              {w.code}: {w.message}
            </div>
          ))}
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
