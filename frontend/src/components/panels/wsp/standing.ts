/**
 * A verdict's standing (FU-7b, operator decision 2026-11-24): an `improved` verdict stands only
 * after a fresh held-out confirmation. It is `improved` when at least one PRIMARY held-out set
 * reads `improved` in it and was scored for the first time by it (`heldout_uses` 1); otherwise it
 * is `improved_unconfirmed`, not to be acted on until a held-out set never scored before confirms
 * it. Every other value stands as it is.
 *
 * The same rule as `backend/src/wsp/standing.py`, read from the run document's verdict alone (no
 * contract field); both are held to one case table, `standing.cases.json`.
 */

export const UNCONFIRMED = 'improved_unconfirmed';

export interface VerdictStanding {
  readonly standing: string;
  readonly confirmedBy: readonly string[];
  /** A2 (D32): a flag beside the standing (`heldout_reused:<set>`, `selected_with_heldout`). */
  readonly notBlind: readonly string[];
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function confirmedBy(verdict: Readonly<Record<string, unknown>>): string[] {
  if (verdict['value'] !== 'improved') return [];
  const sets = Array.isArray(verdict['per_set']) ? (verdict['per_set'] as unknown[]) : [];
  return sets
    .filter(
      (entry): entry is Readonly<Record<string, unknown>> =>
        isRecord(entry) &&
        entry['primary'] === true &&
        entry['value'] === 'improved' &&
        entry['heldout_uses'] === 1,
    )
    .map((entry) => String(entry['name']));
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.map((v) => String(v)) : [];
}

export function verdictStanding(verdict: Readonly<Record<string, unknown>>): VerdictStanding {
  const value = String(verdict['value']);
  const by = confirmedBy(verdict);
  const notBlind = strings(verdict['not_blind']);
  const moves = strings(verdict['out_of_scope_moves']);
  if (value === 'out_of_scope' || (value === 'not_significant' && moves.length > 0)) {
    // A2 (D34): stored `not_significant` with its moves when WSP_EMIT_OUT_OF_SCOPE is off.
    return { standing: 'out_of_scope', confirmedBy: by, notBlind };
  }
  const guards = strings(verdict['mixed_guards']);
  if (value === 'mixed' || (value === 'not_significant' && guards.length > 0)) {
    // A2 (D33): the guard text lives in `mixed_guards`, never in the stored value; the value is
    // stored `not_significant` when WSP_EMIT_MIXED is off.
    return {
      standing: guards.length > 0 ? `mixed:${guards[0]}` : 'mixed',
      confirmedBy: by,
      notBlind,
    };
  }
  if (value !== 'improved') return { standing: value, confirmedBy: by, notBlind };
  return { standing: by.length > 0 ? 'improved' : UNCONFIRMED, confirmedBy: by, notBlind };
}
