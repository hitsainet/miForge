/**
 * Feature 026 (FR-026.17): the Folds screen. A fold writes a gated J-Lens intervention into the
 * weights as a new checkpoint (and its folded control), with no hook; the base is never changed.
 *
 * - `FoldPlanForm` asks `POST /folds/plan` and shows every refusal by name, the foldability
 *   conditions, the lens check and the equivalence phases (`EquivalenceSession`).
 * - "Fold" is offered only for a foldable plan, and sends `POST /folds` with the same body.
 * - `FoldList` reads `GET /folds`: each fold's outcome and equivalence; "Session" opens a written
 *   fold's equivalence session (`FoldSession`, with `FoldReport` once concluded).
 */
import { useCallback, useState, type ReactNode } from 'react';
import { PageHead } from '@/components/layout/PageHead';
import { Button } from '@/components/common/Button';
import { Callout } from '@/components/common/Callout';
import { Card } from '@/components/common/Card';
import { FailureNotice } from '@/components/common/FailureNotice';
import type { ApiFailure } from '@/api/errors';
import { usePolledRead } from '@/hooks/usePolledRead';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';
import {
  listFolds,
  planFold,
  requestFold,
  type FoldPhaseStep,
  type FoldPlan,
  type FoldRecord,
  type FoldRequestBody,
} from '@/api/folds';
import { FoldSession } from './FoldSession';

export const FOLDS_TITLE = 'Folds';
export const FOLDS_SUBTITLE =
  'Write a gated J-Lens intervention into the weights as a new checkpoint, then prove it equal.';
export const FOLDS_POLL_MS = 15_000;

/** The form: both base fields are kept, and `base_from` says which one is sent. */
export interface FoldForm {
  readonly base_from: 'checkpoint' | 'pack';
  readonly base_checkpoint: string;
  readonly pack_id: string;
  readonly lens_slug: string;
  readonly intervention_record_id: string;
  readonly profile_id: string;
}

type TextKey = Exclude<keyof FoldForm, 'base_from'>;

const BASE_FIELDS: Record<FoldForm['base_from'], { key: TextKey; label: string; help: string }> = {
  checkpoint: {
    key: 'base_checkpoint',
    label: 'Base checkpoint',
    help: 'The checkpoint the fold starts from.',
  },
  pack: {
    key: 'pack_id',
    label: 'Pack version',
    help: 'The pack version whose newest run checkpoint is the base (a pack fold).',
  },
};

const FIELDS: readonly { key: TextKey; label: string; help: string }[] = [
  { key: 'lens_slug', label: 'Lens', help: "The J-Lens artifact's slug in miWorkbench." },
  {
    key: 'intervention_record_id',
    label: 'Intervention record',
    help: 'The recorded intervention (with its control) the fold writes.',
  },
  { key: 'profile_id', label: 'Served profile', help: 'The J-Lens profile miServer serves.' },
];

const EMPTY: FoldForm = {
  base_from: 'checkpoint',
  base_checkpoint: '',
  pack_id: '',
  lens_slug: '',
  intervention_record_id: '',
  profile_id: '',
};

function decodeBody(data: unknown): FoldForm | null {
  if (data === null || typeof data !== 'object') return null;
  const row = data as Record<string, unknown>;
  const text = (key: TextKey): string => (typeof row[key] === 'string' ? (row[key] as string) : '');
  return {
    base_from: row.base_from === 'pack' ? 'pack' : 'checkpoint',
    base_checkpoint: text('base_checkpoint'),
    pack_id: text('pack_id'),
    lens_slug: text('lens_slug'),
    intervention_record_id: text('intervention_record_id'),
    profile_id: text('profile_id'),
  };
}

/** The request: exactly one base, the one `base_from` names. */
export function requestBody(form: FoldForm): FoldRequestBody {
  const rest = {
    lens_slug: form.lens_slug,
    intervention_record_id: form.intervention_record_id,
    profile_id: form.profile_id,
  };
  return form.base_from === 'pack'
    ? { pack_id: form.pack_id, ...rest }
    : { base_checkpoint: form.base_checkpoint, ...rest };
}

/** Why each field is typed, not picked: the lens, the record and the profile live in the sibling
 * apps that own them, which miForge cannot list; the base is any checkpoint, typed as copied from
 * the Checkpoints screen. */
const TYPED_REASON = 'named by the app that owns it; miForge has no list of it';

/** The equivalence phases a written fold must pass, in order, with the miServer state each needs. */
export function EquivalenceSession({
  steps,
}: {
  readonly steps: readonly FoldPhaseStep[];
}): ReactNode {
  return (
    <ol className="list-decimal stack-y-1 pl-5 text-sm" aria-label="Equivalence phases">
      {steps.map((step) => (
        <li key={step.phase}>
          <span className="font-mono">{step.phase}</span>: {step.needs}. {step.action}
        </li>
      ))}
    </ol>
  );
}

/** A plan's answer: foldable or every refusal by name, conditions, and the lens check. */
export function FoldPlanView({ plan }: { readonly plan: FoldPlan }): ReactNode {
  return (
    <div className="stack-y-3">
      {plan.foldable ? (
        <Callout tone="accent" title="Foldable">
          Every check passed. The lens the profile serves was fetched and its SHA-256 matched.
        </Callout>
      ) : (
        <Callout tone="error" title="Refused">
          <ul className="stack-y-1">
            {plan.refusals.map((r) => (
              <li key={r.code + r.message}>
                <span className="font-mono">{r.code}</span>: {r.message}
              </li>
            ))}
          </ul>
        </Callout>
      )}
      {plan.conditions.length > 0 && (
        <p className="text-sm">Foldability conditions not met: {plan.conditions.join(', ')}</p>
      )}
      <p className="text-sm">
        Lens check: <span className="font-mono">{plan.lens.state}</span>
        {plan.lens.code !== null && <> ({plan.lens.code})</>}
      </p>
      <EquivalenceSession steps={plan.equivalence_plan} />
    </div>
  );
}

export function FoldList({
  folds,
  onOpen,
}: {
  readonly folds: readonly FoldRecord[];
  readonly onOpen?: (foldId: string) => void;
}): ReactNode {
  if (folds.length === 0) return <p className="text-sm">No fold has been requested.</p>;
  return (
    <table className="w-full text-sm" aria-label="Folds">
      <thead>
        <tr>
          <th className="text-left">Fold</th>
          <th className="text-left">Base</th>
          <th className="text-left">Pack</th>
          <th className="text-left">Outcome</th>
          <th className="text-left">Equivalence</th>
          <th className="text-left">Session</th>
        </tr>
      </thead>
      <tbody>
        {folds.map((f) => (
          <tr key={f.id}>
            <td className="font-mono">{f.checkpoint_name ?? f.id}</td>
            <td className="font-mono">{f.base_checkpoint_name}</td>
            <td className="font-mono">{f.pack_id ?? ''}</td>
            <td>{f.outcome === 'refused' ? `refused (${f.refusal_code ?? ''})` : f.outcome}</td>
            <td>{f.equivalence}</td>
            <td>
              {f.outcome === 'written' && onOpen !== undefined && (
                <Button data-testid={`fold-open-${f.id}`} onClick={() => onOpen(f.id)}>
                  Session
                </Button>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function FoldPage(): ReactNode {
  const persisted = usePersistentState<FoldForm>(DRAFT_KEYS.foldPlan, EMPTY, {
    version: 2,
    decode: decodeBody,
  });
  const body = persisted.value;
  const setBody = (next: FoldForm): void => persisted.set(() => next);
  const fields = [BASE_FIELDS[body.base_from], ...FIELDS];
  // Both base inputs stay on screen and keep their entries; "Base from" says which one is sent.
  const allFields = [BASE_FIELDS.checkpoint, BASE_FIELDS.pack, ...FIELDS];
  const [plan, setPlan] = useState<FoldPlan | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [accepted, setAccepted] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  const [open, setOpen] = useState<string | null>(null);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `version` is the re-read trigger
  const read = useCallback(() => listFolds(), [version]);
  const polled = usePolledRead(read, FOLDS_POLL_MS);
  const complete = fields.every(({ key }) => body[key].trim().length > 0);

  const onPlan = async (): Promise<void> => {
    setAccepted(null);
    const result = await planFold(requestBody(body));
    if (result.ok) {
      setPlan(result.value);
      setFailure(null);
    } else {
      setPlan(null);
      setFailure(result.failure);
    }
  };
  const onFold = async (): Promise<void> => {
    const result = await requestFold(requestBody(body));
    if (result.ok) {
      setAccepted(result.value.fold_id);
      setVersion((n) => n + 1);
    } else setFailure(result.failure);
  };

  return (
    <>
      <PageHead title={FOLDS_TITLE} subtitle={FOLDS_SUBTITLE} />
      <Card className="stack-y-3">
        <h2 className="font-semibold">Plan a fold</h2>
        <label className="block text-sm">
          Base from
          <select
            className="mt-1 block rounded-control border border-line bg-panel px-3 py-2"
            aria-label="Base from"
            data-testid="fold-base-from"
            data-closed-enum="the two kinds of base a fold request accepts (checkpoint or pack_id)"
            value={body.base_from}
            onChange={(e) => {
              setBody({ ...body, base_from: e.target.value === 'pack' ? 'pack' : 'checkpoint' });
              setPlan(null);
            }}
          >
            <option value="checkpoint">A checkpoint</option>
            <option value="pack">A pack version</option>
          </select>
        </label>
        {allFields.map(({ key, label, help }) => (
          <label key={key} className="block text-sm">
            {label}
            <input
              className="mt-1 block w-full min-w-0 rounded-control border border-line bg-panel px-3 py-2 font-mono text-ident"
              aria-label={label}
              data-testid={`fold-${key}-input`}
              data-entry="id-fallback"
              data-entry-reason={TYPED_REASON}
              value={body[key]}
              aria-describedby={`fold-${key}-help`}
              onChange={(e) => {
                setBody({ ...body, [key]: e.target.value });
                setPlan(null);
              }}
            />
            <span id={`fold-${key}-help`} className="text-xs">
              {help}
            </span>
          </label>
        ))}
        <div className="flex gap-2">
          <Button variant="primary" disabled={!complete} onClick={() => void onPlan()}>
            Plan
          </Button>
          <Button disabled={plan?.foldable !== true} onClick={() => void onFold()}>
            Fold
          </Button>
        </div>
        {failure !== null && <FailureNotice failure={failure} surface="the fold" />}
        {accepted !== null && (
          <Callout tone="info" title="Fold queued">
            Fold <span className="font-mono">{accepted}</span> and its control are being written. It
            is unproven until its equivalence session passes.
          </Callout>
        )}
        {plan !== null && <FoldPlanView plan={plan} />}
      </Card>
      <Card className="mt-4 stack-y-2">
        <h2 className="font-semibold">Folds</h2>
        {polled.failure !== null && <FailureNotice failure={polled.failure} surface="the folds" />}
        {polled.value !== null && <FoldList folds={polled.value.folds} onOpen={setOpen} />}
      </Card>
      {open !== null && (
        <Card className="mt-4">
          <FoldSession foldId={open} />
        </Card>
      )}
    </>
  );
}
