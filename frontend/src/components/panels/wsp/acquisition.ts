/**
 * FR-016.65 (WR-66, D34): WSP repairs; it does not acquire. The boundary sentence is the same words
 * as `ACQUISITION_BOUNDARY` in the MCP server (`backend/src/mcp_server/tools/core.py`, shown in
 * `forge_howto("wsp")`); `backend/tests/unit/mcp/test_acquisition_boundary.py` pins the two equal.
 */
export const ACQUISITION_BOUNDARY =
  'WSP repairs; it does not acquire: a repair whose parent scores at chance (AUROC within 0.02 ' +
  'of 0.5) on every primary set has no behaviour to restore, and its verdict is labelled ' +
  'acquisition; a create run builds from zero and is construction, not acquisition.';

/** FR-016.65: the verdict's `acquisition` label, as the run page shows it; null without it. */
export function acquisitionLine(verdict: Readonly<Record<string, unknown>>): string | null {
  return verdict['acquisition'] === true ? `Acquisition. ${ACQUISITION_BOUNDARY}` : null;
}

/** FR-016.61: what moved outside the run's declared scope; null when nothing did. */
export function outOfScopeLine(verdict: Readonly<Record<string, unknown>>): string | null {
  const moves = verdict['out_of_scope_moves'];
  if (!Array.isArray(moves) || moves.length === 0) return null;
  return `Outside the declared scope: ${moves.map(String).join(', ')}`;
}

/** FR-016.61: the frozen scope in words; null for a request frozen before it. */
export function scopeLine(request: Readonly<Record<string, unknown>>): string | null {
  const scope = request['scope'];
  if (scope === null || typeof scope !== 'object') return null;
  const s = scope as Record<string, unknown>;
  const tensors = Array.isArray(s['tensors'])
    ? s['tensors'].map(String).join(', ')
    : 'every editable tensor';
  const metrics = Array.isArray(s['metrics']) ? s['metrics'].map(String).join(', ') : 'none';
  return `Scope: tensors ${tensors}; metrics ${metrics}`;
}
