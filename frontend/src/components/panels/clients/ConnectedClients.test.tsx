/**
 * The Connected clients screen, through the real App, its nav and `fetch` (feature 023; ENH-015
 * FR-14 to FR-16, Q1 a, Q3 a). The network is stubbed at `fetch`, so a deleted route row, nav
 * entry or API call is red here.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { App } from '@/App';
import { ThemeProvider } from '@/contexts/ThemeContext';
import { CONNECTED_CLIENT, answer } from '@/testing/stubBackend';
import { INITIAL_APPROVALS_STATE, useApprovalsStore } from '@/stores/approvalsStore';

const KEY = 'mfg_ck_' + 'K'.repeat(43);
const ID = CONNECTED_CLIENT.client_id;

interface Seen {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
  readonly headers: Headers;
}

let calls: Seen[] = [];
let originalFetch: typeof globalThis.fetch;

beforeEach(() => {
  calls = [];
  window.localStorage.clear();
  useApprovalsStore.setState(INITIAL_APPROVALS_STATE);
  window.history.replaceState(null, '', '/');
  originalFetch = globalThis.fetch;
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
    calls.push({ method, path: url.pathname, body, headers: new Headers(init?.headers) });
    let reply = answer(method, url.pathname);
    if (method === 'POST' && url.pathname === `/api/v1/mcp-clients/${ID}/revoke`) {
      reply = { status: 200, body: { ...CONNECTED_CLIENT, status: 'revoked' } };
    }
    if (method === 'POST' && url.pathname === '/api/v1/mcp-clients/keys') {
      reply = {
        status: 201,
        body: {
          client_id: 'mfg_cl_BBBBBBBBBBBBBBBBBBBBBB',
          client_name: 'Old client',
          kind: 'key',
          key: KEY,
          shown_once: true,
        },
      };
    }
    return Promise.resolve(
      new Response(JSON.stringify(reply.body), {
        status: reply.status,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  }) as typeof globalThis.fetch;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
});

async function openFromTheNav(): Promise<void> {
  render(
    <ThemeProvider>
      <App />
    </ThemeProvider>,
  );
  await userEvent.click(await screen.findByRole('button', { name: /Connected clients/ }));
}

describe('Connected clients', () => {
  it('is reached from the nav and lists each client with FR-14’s facts', async () => {
    await openFromTheNav();
    const row = await screen.findByTestId(`client-${ID}`);
    expect(within(row).getByText('Codex')).toBeInTheDocument();
    expect(within(row).getByText(/127\.0\.0\.1:1455/)).toBeInTheDocument();
    expect(within(row).getByTestId(`client-last-used-${ID}`).textContent).toContain('203.0.113.7');
    expect(within(row).getByText(/by operator/)).toBeInTheDocument();
    expect(calls.some((c) => c.method === 'GET' && c.path === '/api/v1/mcp-clients')).toBe(true);
  });

  it('Revoke asks first, then posts exactly one revoke for that client, as the operator', async () => {
    await openFromTheNav();
    await userEvent.click(await screen.findByTestId(`revoke-${ID}`));
    expect(calls.filter((c) => c.method === 'POST')).toHaveLength(0);
    await userEvent.click(screen.getByTestId(`confirm-revoke-${ID}`));
    await waitFor(() =>
      expect(calls.filter((c) => c.method === 'POST').map((c) => c.path)).toEqual([
        `/api/v1/mcp-clients/${ID}/revoke`,
      ]),
    );
    for (const call of calls) expect(call.headers.has('X-Miforge-Agent')).toBe(false);
  });

  it('a per-client key is issued behind its button, shown once, and gone when dismissed', async () => {
    await openFromTheNav();
    expect(screen.queryByTestId('add-key-form')).toBeNull();
    await userEvent.click(await screen.findByTestId('add-key-client'));
    await userEvent.type(screen.getByTestId('add-key-name'), 'Old client');
    await userEvent.click(screen.getByTestId('add-key-issue'));
    const shown = await screen.findByTestId('issued-key-value');
    expect((shown as HTMLInputElement).value).toBe(KEY);
    expect(screen.getByText(/shown once/i)).toBeInTheDocument();
    const posted = calls.filter((c) => c.method === 'POST');
    expect(posted.map((c) => [c.path, c.body])).toEqual([
      ['/api/v1/mcp-clients/keys', { client_name: 'Old client' }],
    ]);
    await userEvent.click(screen.getByTestId('issued-key-done'));
    expect(screen.queryByTestId('issued-key-value')).toBeNull();
    expect(document.body.innerHTML).not.toContain(KEY);
    expect(JSON.stringify({ ...window.localStorage })).not.toContain(KEY);
  });
});
