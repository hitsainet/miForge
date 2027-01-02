/**
 * The weights identity and the stale-lens boundary, as miForge's answers carry them (feature 024).
 *
 * A lens (miWorkbench's J-lens) holds only for the weights it was fitted on, and it is checked
 * **by identity**: the app holding the lens compares the identity it recorded with the identity of
 * the weights loaded now. miForge serves the identity of each checkpoint, adapter, merge and
 * attached run (`weights_identity`), and marks each lineage and tree node where its weights differ
 * from its parent's (`stale_lens_boundary`). It never clears or refreshes a lens.
 *
 * The field names are the shared cases file's (`docs/schemas/model-weights-identity-cases.json`,
 * vendored from miWorkbench). Every field may be null; a null names its reason in `unrecorded`,
 * and this module never fills one in.
 */
import { apiGet, type ApiResult } from './client';
import { V1 } from './v1';

export type WeightsOrigin = 'hub' | 'checkpoint' | 'adapter' | 'merge' | 'miserver_resident';

export interface WeightsIdentityBase {
  readonly repo_id: string;
  readonly revision: string | null;
  readonly manifest_sha256: string | null;
}

export interface WeightsIdentity {
  readonly repo_id: string;
  readonly revision: string | null;
  readonly quantization: string | null;
  readonly dtype: string | null;
  readonly origin: WeightsOrigin | null;
  readonly weights_sha256: string | null;
  readonly base: WeightsIdentityBase | null;
  readonly commits_since_load: number | null;
  /** field -> why it is null. */
  readonly unrecorded: Readonly<Record<string, string>>;
}

export const STALE_LENS_REASONS = [
  'trained',
  'merged',
  'folded',
  'adapter_applied',
  'trained_from_base',
  'tokenizer_changed',
  'identical',
  'not_compared',
] as const;
export type StaleLensReason = (typeof STALE_LENS_REASONS)[number];

const ORIGINS: readonly WeightsOrigin[] = [
  'hub',
  'checkpoint',
  'adapter',
  'merge',
  'miserver_resident',
];

type Wire = Readonly<Record<string, unknown>>;

function text(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

/**
 * The identity in an answer, or `null` when the answer carries none (a run that is not attached,
 * a backend that predates it) or carries something that is not an identity. Never a filled-in one.
 */
export function asWeightsIdentity(value: unknown): WeightsIdentity | null {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return null;
  const wire = value as Wire;
  if (typeof wire['repo_id'] !== 'string') return null;
  const origin = wire['origin'];
  const base = wire['base'] as Wire | null | undefined;
  const unrecorded = wire['unrecorded'];
  const commits = wire['commits_since_load'];
  return {
    repo_id: wire['repo_id'],
    revision: text(wire['revision']),
    quantization: text(wire['quantization']),
    dtype: text(wire['dtype']),
    origin: ORIGINS.includes(origin as WeightsOrigin) ? (origin as WeightsOrigin) : null,
    weights_sha256: text(wire['weights_sha256']),
    base:
      base !== null && typeof base === 'object' && typeof base['repo_id'] === 'string'
        ? {
            repo_id: base['repo_id'],
            revision: text(base['revision']),
            manifest_sha256: text(base['manifest_sha256']),
          }
        : null,
    commits_since_load: typeof commits === 'number' ? commits : null,
    unrecorded:
      unrecorded !== null && typeof unrecorded === 'object' && !Array.isArray(unrecorded)
        ? Object.fromEntries(
            Object.entries(unrecorded as Wire).filter(
              (entry): entry is [string, string] => typeof entry[1] === 'string',
            ),
          )
        : {},
  };
}

/** A node's boundary reason. An absent or unknown one reads `not_compared`: never a pass. */
export function asStaleLensReason(value: unknown): StaleLensReason {
  return STALE_LENS_REASONS.includes(value as StaleLensReason)
    ? (value as StaleLensReason)
    : 'not_compared';
}

// ------------------------------------------------------------------ what an attach makes stale

/**
 * `GET /api/v1/jlens/impact`, and the `jlens_impact` block of an attach approval's summary
 * (024 FR-024.9): miServer's armed watchlists and active J-Lens profiles, whose lenses will be
 * marked stale when the first changed weight is served. `unknown` when miForge could not read
 * miServer; the server's `sentence` says why. Ids, names and lens digests only.
 */
export interface JlensImpactWatchlist {
  readonly id: string | null;
  readonly name: string | null;
  readonly lens_slug: string | null;
  readonly lens_sha256: string | null;
}

export interface JlensImpactProfile extends JlensImpactWatchlist {
  readonly primitive: string | null;
}

export interface JlensImpact {
  readonly state: 'known' | 'unknown';
  readonly reason: string | null;
  readonly watchlists: readonly JlensImpactWatchlist[] | null;
  readonly profiles: readonly JlensImpactProfile[] | null;
  readonly observed_at: string | null;
  readonly sentence: string;
}

export const JLENS_IMPACT_PATH = `${V1}/jlens/impact`;

function rows(value: unknown): readonly Wire[] | null {
  return Array.isArray(value)
    ? value.filter((row): row is Wire => row !== null && typeof row === 'object')
    : null;
}

/**
 * The impact block in an answer or a summary, or `null` when there is none. A `known` block with
 * a list missing reads as `unknown`: never "nothing will go stale" by default.
 */
export function asJlensImpact(value: unknown): JlensImpact | null {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return null;
  const wire = value as Wire;
  const sentence = text(wire['sentence']);
  if (sentence === null) return null;
  const watchlists = rows(wire['watchlists']);
  const profiles = rows(wire['profiles']);
  const known = wire['state'] === 'known' && watchlists !== null && profiles !== null;
  return {
    state: known ? 'known' : 'unknown',
    reason: text(wire['reason']),
    watchlists: known
      ? watchlists.map((row) => ({
          id: text(row['id']),
          name: text(row['name']),
          lens_slug: text(row['lens_slug']),
          lens_sha256: text(row['lens_sha256']),
        }))
      : null,
    profiles: known
      ? profiles.map((row) => ({
          id: text(row['id']),
          name: text(row['name']),
          primitive: text(row['primitive']),
          lens_slug: text(row['lens_slug']),
          lens_sha256: text(row['lens_sha256']),
        }))
      : null,
    observed_at: text(wire['observed_at']),
    sentence,
  };
}

export async function fetchJlensImpact(): Promise<ApiResult<JlensImpact | null>> {
  const result = await apiGet<unknown>(JLENS_IMPACT_PATH);
  return result.ok ? { ok: true, value: asJlensImpact(result.value) } : result;
}
