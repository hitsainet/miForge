/**
 * F4's scoring providers (ENH-014 PW4, FR-PW4-7): the live registry and its one-prompt check.
 *
 * `POST /providers/{name}/check` is a liveness and capability probe whose **refusal is the
 * product**: it says why a provider cannot be used. It answers the resolved identity, the
 * declared capabilities and the completion's length - never the completion text.
 */
import { apiGet, apiPost, type ApiResult } from './client';
import { V1 } from './v1';

/** One row of `GET /providers` (`ScoreListProvidersAnswer.providers`). */
export interface ProviderRow {
  readonly name: string;
  readonly kind: string;
  readonly model: string | null;
  readonly base_url: string | null;
  readonly available: boolean;
  readonly unavailable_reason: string | null;
  readonly capabilities: readonly string[];
  readonly judge_eligible: boolean;
}

export interface ProviderListing {
  readonly providers: readonly ProviderRow[];
  readonly judge_eligible: readonly string[];
  readonly capability_vocabulary: readonly string[];
}

/** `POST /providers/{name}/check`'s 200 (`ScoreCheckProviderAnswer`). */
export interface ProviderChecked {
  readonly name: string;
  readonly identity: {
    readonly kind: string;
    readonly model: string;
    readonly base_url: string | null;
    readonly engine_version: string | null;
  };
  readonly capabilities: readonly string[];
  readonly available: boolean;
  readonly completion_chars: number;
}

export const fetchProviders = (): Promise<ApiResult<ProviderListing>> =>
  apiGet<ProviderListing>(`${V1}/providers`);

/** One prompt to the named provider. No body: the route's own default prompt is used. */
export const checkProvider = (name: string): Promise<ApiResult<ProviderChecked>> =>
  apiPost<ProviderChecked>(`${V1}/providers/${encodeURIComponent(name)}/check`);
