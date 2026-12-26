/**
 * A client connection's approval card (feature 023; ENH-015 FR-7, D10): its own words, its named
 * approve button, the one-line "who and from where", and the non-loopback badge visible without
 * opening anything.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ACTION_LABEL, APPROVE_LABEL, ApprovalCard, connectionLine } from './ApprovalCard';
import type { Approval } from '@/api/approvals';

function connection(loopback: boolean): Approval {
  return {
    approval_id: 'apr_' + '1'.repeat(32),
    action: 'mcp_client_connect',
    status: 'pending',
    summary: {
      client_id: 'mfg_cl_AAAAAAAAAAAAAAAAAAAAAA',
      client_name: 'Codex',
      redirect_uri: loopback
        ? 'http://127.0.0.1:1455/cb'
        : 'https://claude.ai/api/mcp/auth_callback',
      redirect_is_loopback: loopback,
      warnings: loopback ? [] : ['non_loopback_redirect'],
      source_address: '203.0.113.7',
      user_agent: 'codex/0.172.0',
      scope: 'full',
      resource: 'https://mcp-forge.example.com/mcp',
      issuer: 'https://mcp-forge.example.com',
    },
    requested_by: 'client:mfg_cl_AAAAAAAAAAAAAAAAAAAAAA',
    decided_by: null,
    reason: null,
    result: null,
    error: null,
    created_at: '2026-12-01T10:00:00+00:00',
    decided_at: null,
    expires_at: '2026-12-01T10:10:00+00:00',
    payload: { request_id: 'mar_x' },
  };
}

describe('the client-connection card', () => {
  it('names the action and its approve button', () => {
    expect(ACTION_LABEL.mcp_client_connect).toBe('Connect an MCP client');
    expect(APPROVE_LABEL.mcp_client_connect).toBe('Approve and connect client');
  });

  it('says who and from where, and shows the D10 facts', () => {
    render(<ApprovalCard approval={connection(true)} />);
    expect(
      screen.getByText("Codex on 203.0.113.7 wants to use miForge's tools."),
    ).toBeInTheDocument();
    expect(screen.getByText('http://127.0.0.1:1455/cb')).toBeInTheDocument();
    expect(screen.getByText('codex/0.172.0')).toBeInTheDocument();
    expect(screen.queryByTestId(`approval-non-loopback-apr_${'1'.repeat(32)}`)).toBeNull();
  });

  it('warns, visibly, when the client returns to an address that is not loopback', () => {
    render(<ApprovalCard approval={connection(false)} />);
    expect(screen.getByTestId(`approval-non-loopback-apr_${'1'.repeat(32)}`)).toBeVisible();
    expect(connectionLine({})).toBe("A client wants to use miForge's tools.");
  });
});
