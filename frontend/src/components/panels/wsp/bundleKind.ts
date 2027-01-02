/**
 * Feature 034 (FTASKS 5.2, 15.2): a bundle kind in words, for the import status and the bundle
 * list. An unknown kind shows as its wire name.
 */
import type { WspBarrierFn, WspBundleDetail } from '@/api/wsp';

export const BUNDLE_KIND_LABELS: Readonly<Record<string, string>> = {
  linear_probe: 'Linear probe',
  sae: 'SAE',
  jlens_layers: 'J-Lens layers',
  jlens_watchlist: 'J-Lens watchlist',
  mlp_probe: 'MLP probe',
  barrier_probe: 'Barrier probe',
};

export function bundleKindLabel(kind: string | null | undefined): string {
  if (kind === null || kind === undefined || kind === '') return 'unknown kind';
  return BUNDLE_KIND_LABELS[kind] ?? kind;
}

/** How the sub-barriers compose into one barrier value, in words. */
export const MERGE_LABELS: Readonly<Record<string, string>> = {
  lse: 'log-sum-exp',
  min: 'minimum',
};

/** A number as the bundle carries it, without float noise (20, 0.5, 1e-6). */
function num(x: number): string {
  return Number.isFinite(x) ? String(Number(x.toPrecision(6))) : String(x);
}

/**
 * 034-B (FTASKS 15.2; FTDD §6.10): a barrier bundle's shape for the bundle list and the import
 * status: K (and the sub-barrier names, when they are names and not "0".."K-1"), κ, δ and the
 * merge rule, read from the manifest's `function.barrier`. `null` for any other bundle, or one not
 * yet imported.
 */
export function barrierShapeText(fn: WspBarrierFn | null | undefined): string | null {
  if (fn === null || fn === undefined || !Array.isArray(fn.barriers)) return null;
  const k = fn.barriers.length;
  const unnamed = fn.barriers.every((name, i) => name === String(i));
  const names = unnamed ? '' : ` (${fn.barriers.join(', ')})`;
  const merge = MERGE_LABELS[fn.merge] ?? fn.merge;
  return (
    `K = ${k} sub-barrier${k === 1 ? '' : 's'}${names}, κ = ${num(fn.kappa)}, ` +
    `δ = ${num(fn.delta)}, merge ${fn.merge} (${merge})`
  );
}

/** The barrier block of a bundle detail answer's manifest, or `null`. */
export function barrierFnOf(
  detail: Partial<Pick<WspBundleDetail, 'manifest'>> | null | undefined,
): WspBarrierFn | null {
  return detail?.manifest?.function?.barrier ?? null;
}
