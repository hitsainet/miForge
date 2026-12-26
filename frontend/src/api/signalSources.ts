/**
 * R-02.4-.7's signal sources, **from the live registry** (FR-009.33's "Signal source" row).
 *
 * Availability is computed per call, so configuring a generation provider makes
 * self-generation available without a restart. An unavailable source is **listed with its
 * reason**, never omitted and never a mute disabled control.
 *
 * `requires` is what makes the form honest about the rest of the definition: a source that
 * `needs_selector` tells the operator a selector configuration is part of this run before
 * they submit, rather than after F6 refuses it.
 */
import { apiGet, apiPost, type ApiResult } from './client';
import { V1 } from './v1';

export interface SignalSourceRow {
  readonly name: string;
  readonly part_kind: string | null;
  readonly objective: string | null;
  readonly requires: {
    readonly part_kind: string | null;
    readonly selector: boolean;
    readonly grader: boolean;
    readonly generation_provider: boolean;
  };
  readonly available: boolean;
  readonly unavailable_reason: string | null;
  readonly summary: string;
}

export interface SignalSourceListing {
  readonly sources: readonly SignalSourceRow[];
  readonly count: number;
  readonly available: number;
}

export const SIGNAL_SOURCES_PATH = `${V1}/signal-sources`;

export const fetchSignalSources = (): Promise<ApiResult<SignalSourceListing>> =>
  apiGet<SignalSourceListing>(SIGNAL_SOURCES_PATH);

/**
 * `POST /signal-sources/preflight`'s 200 (`SignalPreflightSignalSourceAnswer`), the fields the
 * New run check shows. The rest of the resolution is kept as served.
 */
export interface SourcePreflight {
  readonly source: string;
  readonly objective: string;
  readonly batch_size: number;
  readonly parts: readonly { readonly part_id: string; readonly kind: string }[];
  readonly [key: string]: unknown;
}

/**
 * Resolve a signal-source specification, or refuse by name (ENH-014 PW4, FR-PW4-8). Synchronous,
 * no GPU and no model. `/runs/validate` does not call it, so this is the only check of the
 * source before a run is defined. The body is exactly `{spec}`.
 */
export const preflightSignalSource = (
  spec: Readonly<Record<string, unknown>>,
): Promise<ApiResult<SourcePreflight>> =>
  apiPost<SourcePreflight>(`${SIGNAL_SOURCES_PATH}/preflight`, { spec });
