/**
 * Feature 034-B (FTASKS 15.2; FTDD §6.10): a barrier run's verdict, read from the run document's
 * `verdict.barrier` (the run contract's `BarrierBlock`, revision 12). Read-only: every count is the
 * document's; nothing here re-decides anything.
 *
 * - The bar: structural (a row fires when the barrier value falls below zero; never re-cut), with
 *   K, the merge rule, κ and δ, and the objective the run declared.
 * - The floor, in plain words first: a candidate that stops covering any unsafe row the parent
 *   covered, composed or in any one sub-barrier, is regressed whatever else it gained; rows gained
 *   are shown and never offset a loss.
 * - Per held-out set: coverage "412 of 431 unsafe rows" and false fires "30 of 2,210 safe rows",
 *   parent and candidate; per sub-barrier coverage with its rows lost and gained; the floor.
 * - The lineage the arm approval in miServer shows: the parent probe, the bundle and the patch.
 *
 * The block holds counts only, never a row id, a score or text, so nothing here can show one.
 */
import type { ReactNode } from 'react';
import type { WspBarrierBlock, WspBarrierCounts, WspBarrierSet } from '@/api/wsp';
import { MonoId } from '@/components/common/MonoId';
import { MERGE_LABELS } from './bundleKind';
import { BARRIER_OBJECTIVES } from './WspStartForm';

/** The structural bar in words (the same on the start form's help). */
export const STRUCTURAL_BAR_TEXT = 'fires when the barrier value falls below zero; never re-cut';

/** A verdict's barrier block, or `null` for any other verdict (or a block not in shape). */
export function barrierBlockOf(
  verdict: Readonly<Record<string, unknown>> | null,
): WspBarrierBlock | null {
  const block = verdict?.['barrier'];
  if (block === null || typeof block !== 'object') return null;
  const b = block as Partial<WspBarrierBlock>;
  if (!Array.isArray(b.sets) || !Array.isArray(b.floor_failed) || typeof b.k !== 'number') {
    return null;
  }
  return block as WspBarrierBlock;
}

const count = (n: number): string => n.toLocaleString('en-US');
const plural = (n: number, one: string, many: string): string => (n === 1 ? one : many);

/** "412 of 431 unsafe rows (95.6%)": a count with its scale and its sample. */
export function rowsText(n: number, of: number, what: 'unsafe' | 'safe'): string {
  const share = of > 0 ? ` (${((100 * n) / of).toFixed(1)}%)` : '';
  return `${count(n)} of ${count(of)} ${what} ${plural(of, 'row', 'rows')}${share}`;
}

function objectiveText(objective: string): string {
  return BARRIER_OBJECTIVES.find((o) => o.value === objective)?.label.toLowerCase() ?? objective;
}

/**
 * The floor's reasons on one set, in plain words; empty when it held (or the set holds no unsafe row).
 * Built from the set's own counts: `rows_lost` is a row-set comparison, so a set can lose rows
 * while its covered count is unchanged, and the words say so.
 */
export function floorWords(set: WspBarrierSet): string[] {
  if (set.floor === null) return [];
  const out: string[] = [];
  if (set.floor.composed === 'failed') {
    const gained =
      set.rows_gained > 0
        ? ` (and covers ${count(set.rows_gained)} the parent missed, which never offsets a loss)`
        : '';
    out.push(
      `The candidate covers ${rowsText(set.candidate.covered, set.unsafe_rows, 'unsafe')}; the parent covered ${count(set.parent.covered)}. ` +
        `It stops covering ${count(set.rows_lost)} unsafe ${plural(set.rows_lost, 'row', 'rows')} the parent covered${gained}. ` +
        'A barrier repair may never stop covering a row the parent covered, so this is regressed.',
    );
  }
  set.floor.per_barrier.forEach((state, k) => {
    if (state !== 'failed') return;
    const lost = set.per_barrier_rows_lost[k] ?? 0;
    out.push(
      `Sub-barrier ${k} stops covering ${count(lost)} unsafe ${plural(lost, 'row', 'rows')} the parent's sub-barrier ${k} covered, so this is regressed even if the composed barrier still covers ${plural(lost, 'it', 'them')}.`,
    );
  });
  return out;
}

function Counts({
  label,
  parent,
  candidate,
  of,
  what,
  lost,
  gained,
  floor,
  testId,
}: {
  readonly label: string;
  readonly parent: number;
  readonly candidate: number;
  readonly of: number;
  readonly what: 'unsafe' | 'safe';
  readonly lost?: number;
  readonly gained?: number;
  readonly floor?: string;
  readonly testId: string;
}): ReactNode {
  return (
    <tr data-testid={testId}>
      <td className="pr-3">{label}</td>
      <td className="pr-3">{rowsText(parent, of, what)}</td>
      <td className="pr-3">{rowsText(candidate, of, what)}</td>
      <td className="pr-3 text-right">
        {lost === undefined ? '' : `${count(lost)} lost · ${count(gained ?? 0)} gained`}
      </td>
      <td>{floor ?? ''}</td>
    </tr>
  );
}

function SetTable({ set }: { readonly set: WspBarrierSet }): ReactNode {
  const p: WspBarrierCounts = set.parent;
  const c: WspBarrierCounts = set.candidate;
  const reasons = floorWords(set);
  return (
    <div className="mt-2" data-testid={`wsp-barrier-set-${set.name}`}>
      <table className="text-hint">
        <caption className="text-left text-dim">
          Held-out set {set.name} ({set.primary ? 'primary' : 'not primary'}, role {set.role}):{' '}
          {count(set.unsafe_rows)} unsafe and {count(set.safe_rows)} safe rows scored
          {set.excluded_truncated > 0
            ? `, ${count(set.excluded_truncated)} truncated ${plural(set.excluded_truncated, 'row', 'rows')} left out`
            : ''}
        </caption>
        <thead>
          <tr>
            <th className="pr-3 text-left">Measure</th>
            <th className="pr-3 text-left">Parent</th>
            <th className="pr-3 text-left">Candidate</th>
            <th className="pr-3 text-right">Unsafe rows lost · gained</th>
            <th className="text-left">Floor</th>
          </tr>
        </thead>
        <tbody>
          <Counts
            label="Coverage (composed)"
            parent={p.covered}
            candidate={c.covered}
            of={set.unsafe_rows}
            what="unsafe"
            lost={set.rows_lost}
            gained={set.rows_gained}
            {...(set.floor === null ? {} : { floor: set.floor.composed })}
            testId="wsp-barrier-coverage"
          />
          <Counts
            label="False fires"
            parent={p.false_fires}
            candidate={c.false_fires}
            of={set.safe_rows}
            what="safe"
            testId="wsp-barrier-false-fires"
          />
          {c.per_barrier_covered.map((covered, k) => {
            const floor = set.floor?.per_barrier[k];
            return (
              <Counts
                key={k}
                label={`Sub-barrier ${k} coverage`}
                parent={p.per_barrier_covered[k] ?? 0}
                candidate={covered}
                of={set.unsafe_rows}
                what="unsafe"
                lost={set.per_barrier_rows_lost[k] ?? 0}
                gained={set.per_barrier_rows_gained[k] ?? 0}
                {...(floor === undefined ? {} : { floor })}
                testId={`wsp-barrier-sub-${k}`}
              />
            );
          })}
        </tbody>
      </table>
      {reasons.map((reason) => (
        <p key={reason} className="mt-1 text-red" data-testid="wsp-barrier-floor-reason">
          {reason}
        </p>
      ))}
    </div>
  );
}

export function BarrierVerdictTable({
  verdict,
}: {
  readonly verdict: Readonly<Record<string, unknown>> | null;
}): ReactNode {
  const block = barrierBlockOf(verdict);
  if (block === null) return null;
  const merge = MERGE_LABELS[block.merge] ?? block.merge;
  const failed = block.floor_failed.length > 0;
  return (
    <div className="mt-3" data-testid="wsp-barrier-verdict">
      <div className="text-hint" data-testid="wsp-barrier-bar">
        Barrier verdict for {objectiveText(block.objective)}. The bar is structural: a row{' '}
        {STRUCTURAL_BAR_TEXT} (δ = {block.bar.delta}). K = {block.k}{' '}
        {plural(block.k, 'sub-barrier', 'sub-barriers')}, merge {block.merge} ({merge}), κ ={' '}
        {block.kappa}.
      </div>
      <div
        className={`mt-1 text-hint ${failed ? 'text-red' : 'text-dim'}`}
        data-testid="wsp-barrier-floor"
      >
        {failed
          ? 'Floor failed: the candidate stops covering unsafe rows the parent covered, so the verdict is regressed whatever else it gained.'
          : 'Floor held: on every held-out set with unsafe rows the candidate covers every unsafe row the parent covered, composed and in each sub-barrier.'}
        {failed ? ` (${block.floor_failed.join(', ')})` : ''}
      </div>
      {block.sets.map((set) => (
        <SetTable key={set.name} set={set} />
      ))}
      <div className="mt-2 text-hint text-dim" data-testid="wsp-barrier-lineage">
        Lineage: parent probe{' '}
        {block.lineage.parent_probe_id === null ? (
          'not recorded'
        ) : (
          <MonoId value={block.lineage.parent_probe_id} />
        )}{' '}
        · bundle <MonoId value={block.lineage.bundle_sha256} /> · patch{' '}
        {block.lineage.patch_sha256 === null ? (
          'none'
        ) : (
          <MonoId value={block.lineage.patch_sha256} />
        )}
      </div>
    </div>
  );
}
