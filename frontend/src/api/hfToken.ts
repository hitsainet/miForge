/**
 * The Hugging Face token setting (`backend/src/api/v1/endpoints/hf_token.py`).
 *
 * `GET /hf-token` serves whether a token is saved (masked as `hf_…abcd`, never the token) and
 * which credential an operator's Hub call uses now. `PUT` saves a token (encrypted on the
 * server), `DELETE` clears it, `POST /hf-token/test` asks the Hub who it belongs to and whether
 * it can read each named repository. **Never sends `X-Miforge-Agent`**: the Settings screen is
 * the operator, and an agent is refused all three writes.
 */
import { apiDelete, apiGet, apiPost, apiPut, type ApiResult } from './client';
import { V1 } from './v1';

/** Which credential an operator's Hub call uses: saved here, `HF_TOKEN`, the token file, none. */
export type HfTokenSource = 'settings' | 'env' | 'token_file' | 'none';

export interface HfTokenStatus {
  readonly stored: boolean;
  readonly masked: string | null;
  /** Why a saved token cannot be opened: `key_missing`, `key_mismatch`, `corrupt`. */
  readonly stored_error: string | null;
  readonly source: HfTokenSource;
  readonly env_configured: boolean;
  readonly token_file_present: boolean;
  readonly encryption_available: boolean;
  readonly updated_at: string | null;
  readonly last_verified_at: string | null;
  readonly user: string | null;
  readonly last_check_error: string | null;
  readonly agents_use_it: boolean;
  /** The repositories an agent may test the token against: the operator's list and the ones
   * a request the operator approved named. Any other is refused `hf_token_test_repo_not_named`. */
  readonly agent_test_repos: {
    readonly named: readonly string[];
    readonly approved: readonly string[];
  };
}

export interface HfTokenRepoAccess {
  readonly repo: string;
  readonly accessible: boolean;
  /** `gated`, `not_found`, `invalid`, `network` or `token_failed`. */
  readonly reason: string | null;
}

export interface HfTokenTestResult {
  readonly ok: boolean;
  readonly reason: string | null;
  readonly user: string | null;
  readonly source: string;
  readonly masked: string | null;
  readonly repos: readonly HfTokenRepoAccess[];
  readonly checked_at: string;
  readonly recorded: boolean;
}

export const HF_TOKEN_PATH = `${V1}/hf-token`;

export const readHfToken = (): Promise<ApiResult<HfTokenStatus>> =>
  apiGet<HfTokenStatus>(HF_TOKEN_PATH);

export const saveHfToken = (token: string): Promise<ApiResult<HfTokenStatus>> =>
  apiPut<HfTokenStatus>(HF_TOKEN_PATH, { token });

export const clearHfToken = (): Promise<ApiResult<HfTokenStatus>> =>
  apiDelete<HfTokenStatus>(HF_TOKEN_PATH);

/** Replace the operator's list of repositories an agent may test (operator only). */
export const saveHfTokenTestRepos = (repos: readonly string[]): Promise<ApiResult<HfTokenStatus>> =>
  apiPut<HfTokenStatus>(`${HF_TOKEN_PATH}/test-repos`, { repos });

/** Test the typed token when one is given, else the one a Hub call uses now. */
export const testHfToken = (
  repos: readonly string[],
  token?: string,
): Promise<ApiResult<HfTokenTestResult>> => {
  const typed = token?.trim() ?? '';
  return apiPost<HfTokenTestResult>(
    `${HF_TOKEN_PATH}/test`,
    typed === '' ? { repos } : { repos, token: typed },
  );
};
