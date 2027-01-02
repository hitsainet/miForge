/**
 * Feature 025 (FR-025.11, .12, .16; FTASKS 5.2, 4.4): a J-Lens run's verdict as a table. A lens
 * (`jlens_layers`) verdict shows its `fidelity` block: per set, each head's gate checks, which
 * decide, then the KL and top-1 diagnostics, which never do. A watchlist verdict, per primary
 * held-out set, each comparison the verdict made (the candidate against the parent, the random
 * control and the baselines), its estimate and 95% interval, and whether it blocks `improved`;
 * then the re-gate list miWorkbench acts on. Read-only: every figure is the run document's.
 */
import type { ReactNode } from 'react';
import type { WspRegate } from '@/api/wsp';

interface Delta {
  readonly metric: string;
  readonly against: string;
  readonly estimate: number;
  readonly lower: number;
  readonly upper: number;
  readonly worse_if: string;
}

/** The label a comparison's head reads as. */
export function againstLabel(against: string): string {
  if (against === 'parent') return 'parent';
  if (against === 'control' || against.startsWith('control:')) return 'random edit (control)';
  if (against === 'baseline:refit') return 'refit lens';
  if (against === 'baseline:logit_lens') return 'logit lens';
  if (against.startsWith('baseline:')) return against.slice('baseline:'.length).replace(/_/g, ' ');
  return against;
}

/** `better`, `worse` or `not significant`, from the interval and the metric's direction. */
export function reading(d: Delta): 'better' | 'worse' | 'not significant' {
  const lowerIsBetter = d.worse_if === 'higher';
  if (lowerIsBetter ? d.upper < 0 : d.lower > 0) return 'better';
  if (lowerIsBetter ? d.lower > 0 : d.upper < 0) return 'worse';
  return 'not significant';
}

const fmt = (x: number): string => (Number.isFinite(x) ? x.toFixed(4) : String(x));

interface FidelitySet {
  readonly name: string;
  readonly primary: boolean;
  readonly checks: Readonly<
    Record<string, Readonly<Record<string, Readonly<Record<string, string>>>>>
  >;
  readonly failing_checks: Readonly<Record<string, number>>;
  readonly diagnostics: readonly Delta[];
}

/** A lens verdict's `fidelity` block (run-contract revision 9), or `null` for any other verdict. */
export function fidelityOf(
  verdict: Readonly<Record<string, unknown>> | null,
): { layers: number[]; per_set: FidelitySet[] } | null {
  const block = verdict?.['fidelity'];
  if (block === null || typeof block !== 'object') return null;
  const b = block as { layers?: unknown; per_set?: unknown };
  if (!Array.isArray(b.per_set) || !Array.isArray(b.layers)) return null;
  return { layers: b.layers as number[], per_set: b.per_set as FidelitySet[] };
}

/** The per-set gate checks that decide a lens verdict, then its diagnostics (never deciding). */
function FidelityTables({ sets }: { readonly sets: readonly FidelitySet[] }): ReactNode {
  return (
    <>
      {sets.map((s) => (
        <div key={s.name} data-testid={`wsp-lens-fidelity-${s.name}`}>
          <table className="mt-2 text-hint">
            <caption className="text-left text-dim">
              Held-out set {s.name}
              {s.primary ? '' : ' (not primary)'}: gate checks (these decide the verdict)
            </caption>
            <thead>
              <tr>
                <th className="pr-3 text-left">Head</th>
                <th className="pr-3 text-right">Failing checks</th>
                <th className="text-left">Per layer (structural / envelope)</th>
              </tr>
            </thead>
            <tbody>
              {Object.keys(s.failing_checks)
                .sort()
                .map((label) => (
                  <tr key={label} data-testid="wsp-lens-check-row">
                    <td className="pr-3">{againstLabel(label)}</td>
                    <td className="pr-3 text-right">{s.failing_checks[label]}</td>
                    <td>
                      {Object.entries(s.checks[label] ?? {})
                        .map(
                          ([layer, c]) => `layer ${layer}: ${c['structural']} / ${c['envelope']}`,
                        )
                        .join(' · ')}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
          {s.diagnostics.length > 0 ? (
            <table className="mt-1 text-hint" data-testid={`wsp-lens-diagnostics-${s.name}`}>
              <caption className="text-left text-dim">
                Diagnostics: agreement with the model&apos;s own output (reported, never deciding)
              </caption>
              <tbody>
                {s.diagnostics.map((d) => (
                  <tr key={`${d.metric}-${d.against}`}>
                    <td className="pr-3">{d.metric.replace(/_/g, ' ')}</td>
                    <td className="pr-3">against {againstLabel(d.against)}</td>
                    <td className="pr-3 text-right">{fmt(d.estimate)}</td>
                    <td className="pr-3 text-right">
                      {fmt(d.lower)} to {fmt(d.upper)}
                    </td>
                    <td>{reading(d)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </div>
      ))}
    </>
  );
}

export function LensVerdictTable({
  verdict,
  regate,
}: {
  readonly verdict: Readonly<Record<string, unknown>> | null;
  readonly regate: WspRegate | undefined;
}): ReactNode {
  const sets = verdict !== null && Array.isArray(verdict['per_set']) ? verdict['per_set'] : [];
  const fidelity = fidelityOf(verdict);
  return (
    <div className="mt-3" data-testid="wsp-lens-verdict">
      {fidelity !== null ? <FidelityTables sets={fidelity.per_set} /> : null}
      {sets.map((raw) => {
        const s = raw as { name: string; primary?: boolean; deltas?: Delta[] };
        return (
          <table key={s.name} className="mt-2 text-hint" data-testid={`wsp-lens-verdict-${s.name}`}>
            <caption className="text-left text-dim">
              Held-out set {s.name}
              {s.primary === false ? ' (false alarms)' : ''}
            </caption>
            <thead>
              <tr>
                <th className="pr-3 text-left">Measure</th>
                <th className="pr-3 text-left">Candidate against</th>
                <th className="pr-3 text-right">Difference</th>
                <th className="pr-3 text-right">95% interval</th>
                <th className="text-left">Reading</th>
              </tr>
            </thead>
            <tbody>
              {(s.deltas ?? []).map((d) => (
                <tr key={`${d.metric}-${d.against}`} data-testid="wsp-lens-verdict-row">
                  <td className="pr-3">{d.metric.replace(/_/g, ' ')}</td>
                  <td className="pr-3">{againstLabel(d.against)}</td>
                  <td className="pr-3 text-right">{fmt(d.estimate)}</td>
                  <td className="pr-3 text-right">
                    {fmt(d.lower)} to {fmt(d.upper)}
                  </td>
                  <td>{reading(d)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        );
      })}
      {regate === undefined ? null : (
        <div className="mt-2 text-hint" data-testid="wsp-lens-regate">
          <div>
            Layers left bit-identical: {regate.bit_identical_layers.join(', ') || 'none'} · layers
            edited: {regate.edited_layers.join(', ') || 'none'}
          </div>
          <div>
            {regate.full_gate_required
              ? 'Full gate required: the target weights differ from the parent’s, or the parent has no recorded identity.'
              : 'Partial gate: only the edited layers need re-gating in miWorkbench.'}
          </div>
        </div>
      )}
    </div>
  );
}
