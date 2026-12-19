/**
 * Chains (ENH-014 PW4; FR-PW4-15, -16; PW4-D8): the twin of `forge_list_chains`,
 * `forge_get_chain`, `forge_stop_chain` and `forge_create_chain`. A chain is an ordered list of at
 * least two run definitions, each with what advances past it (`schemas/chain.py` `ChainSpec`).
 * The operator's create files no approval; an agent's waits for `gpu_start` (or
 * `hotupdate_attach`).
 */
import { apiGet, apiPost, type ApiResult } from './client';
import { V1 } from './v1';

export const CHAINS_PATH = `${V1}/chains`;

/** The reasons a stage may advance on (`schemas/chain.py` `AdvanceOn`). */
export const ADVANCE_ON = ['step_count', 'test_threshold', 'loss_plateau'] as const;
export type AdvanceOn = (typeof ADVANCE_ON)[number];

export interface ChainRow {
  readonly chain_id: string;
  readonly name: string;
  readonly status: string;
  readonly current_stage: number;
  readonly stage_count: number;
  readonly halt_code: string | null;
  readonly halt_detail: string | null;
  readonly created_at: string | null;
  readonly finished_at: string | null;
}

export interface ChainStage {
  readonly stage_index: number;
  readonly run_id: string | null;
  readonly advance_on: readonly string[];
  readonly run_status: string | null;
  readonly advance_decision: {
    readonly stop_reason: string;
    readonly advances: boolean;
    readonly halt_code: string | null;
  } | null;
}

export interface ChainDetail extends ChainRow {
  readonly stages: readonly ChainStage[];
}

export interface ChainStopAnswer {
  readonly chain_id: string;
  readonly action: string;
  readonly reason: string;
  readonly detail: string | null;
  readonly stage_index: number;
  readonly stage_stop: {
    readonly run_id: string;
    readonly already_terminal?: boolean | null;
  } | null;
}

export interface ChainStageSpec {
  readonly definition: Readonly<Record<string, unknown>>;
  readonly advance_on: readonly AdvanceOn[];
}

export const listChains = (): Promise<ApiResult<{ readonly chains: readonly ChainRow[] }>> =>
  apiGet<{ readonly chains: readonly ChainRow[] }>(CHAINS_PATH);

export const fetchChain = (chainId: string): Promise<ApiResult<ChainDetail>> =>
  apiGet<ChainDetail>(`${CHAINS_PATH}/${chainId}`);

export const stopChain = (chainId: string): Promise<ApiResult<ChainStopAnswer>> =>
  apiPost<ChainStopAnswer>(`${CHAINS_PATH}/${chainId}/stop`);

export const createChain = (
  name: string,
  stages: readonly ChainStageSpec[],
): Promise<ApiResult<ChainDetail>> => apiPost<ChainDetail>(CHAINS_PATH, { name, stages });
