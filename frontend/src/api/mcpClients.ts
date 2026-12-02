/**
 * Connected clients (feature 023; ENH-015 FR-14 to FR-17): the MCP clients approved to use
 * miForge's tools, Revoke, and a per-client key for a client that cannot connect itself.
 *
 * Operator only: the backend refuses an agent `403 mcp_clients_operator_only`, and nothing in the
 * frontend sends `X-Miforge-Agent`. A key appears in exactly one answer, `issueClientKey`'s.
 */
import { apiGet, apiPost, type ApiResult } from './client';
import { V1 } from './v1';

export interface ConnectedClient {
  readonly client_id: string;
  readonly client_name: string;
  readonly kind: 'oauth' | 'key';
  readonly redirect_uris: readonly string[];
  readonly resource: string | null;
  readonly approved_by: string;
  readonly approved_at: string;
  readonly last_used_at: string | null;
  readonly last_source_address: string | null;
  readonly last_user_agent: string | null;
  readonly status: 'active' | 'revoked';
  readonly revoked_at: string | null;
  readonly revoked_by: string | null;
  readonly revoked_reason: null | 'operator' | 'refresh_token_reuse' | 'authorization_code_reuse';
}

export interface ConnectedClientList {
  readonly clients: readonly ConnectedClient[];
  readonly count: number;
}

export interface IssuedKey {
  readonly client_id: string;
  readonly client_name: string;
  readonly kind: 'key';
  readonly key: string;
  readonly shown_once: true;
}

export const MCP_CLIENTS_PATH = `${V1}/mcp-clients`;

export const listConnectedClients = (): Promise<ApiResult<ConnectedClientList>> =>
  apiGet<ConnectedClientList>(MCP_CLIENTS_PATH);

export const revokeConnectedClient = (clientId: string): Promise<ApiResult<ConnectedClient>> =>
  apiPost<ConnectedClient>(`${MCP_CLIENTS_PATH}/${encodeURIComponent(clientId)}/revoke`);

export const issueClientKey = (clientName: string): Promise<ApiResult<IssuedKey>> =>
  apiPost<IssuedKey>(`${MCP_CLIENTS_PATH}/keys`, { client_name: clientName });
