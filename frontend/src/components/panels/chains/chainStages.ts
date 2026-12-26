/**
 * The stages a new chain is being built from (ENH-014 PW4-D8). Each is a run definition New run
 * built with its own fields (`DefinitionFields`, `buildBody`): New run's "Add as a chain stage"
 * appends one, and the Chains screen gives each its advance rule. Kept for this browser tab only
 * (`sessionStorage`), and read defensively: storage may be absent.
 */
import type { AdvanceOn } from '@/api/chains';

export interface StagedDefinition {
  readonly definition: Readonly<Record<string, unknown>>;
  readonly advance_on: readonly AdvanceOn[];
}

const KEY = 'miforge.chain-stages.v1';

export function readStages(): StagedDefinition[] {
  try {
    const raw = globalThis.sessionStorage?.getItem(KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? (parsed as StagedDefinition[]) : [];
  } catch {
    return [];
  }
}

export function writeStages(stages: readonly StagedDefinition[]): void {
  try {
    globalThis.sessionStorage?.setItem(KEY, JSON.stringify(stages));
  } catch {
    // Storage refused (private window): the stages live only in the screen's own state.
  }
}

export function addStage(definition: Readonly<Record<string, unknown>>): void {
  writeStages([...readStages(), { definition, advance_on: ['step_count'] }]);
}
