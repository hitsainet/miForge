/**
 * The Hugging Face token card: it calls the four routes the backend declares, once each, with
 * the operator's identity, and it never draws the token it was given (only the server's mask).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { HfTokenCard } from './HfTokenCard';
import { SettingsPage } from './SettingsPage';
import { HF_TOKEN_STATUS } from '@/testing/stubBackend';

// Not a real token. Built in two parts so the tracked-file credential scanner
// (backend test_no_secrets_in_artifacts) does not read a fixture as a committed secret.
const TOKEN = 'hf_FAKEsentinel' + 'TOKEN0123456789abcdWXYZ';
const SAVED = { ...HF_TOKEN_STATUS, stored: true, masked: 'hf_…WXYZ', source: 'settings' };

let calls: { url: string; method: string; body: unknown; headers: Record<string, string> }[] = [];

function answer(url: string, method: string): unknown {
  if (url.endsWith('/hf-token/test'))
    return {
      ok: true,
      reason: null,
      user: 'operator-user',
      source: 'typed',
      masked: 'hf_…WXYZ',
      repos: [{ repo: 'org/closed', accessible: false, reason: 'gated' }],
      checked_at: '2026-12-24T10:00:00+00:00',
      recorded: false,
    };
  if (url.endsWith('/hf-token/test-repos'))
    return {
      ...HF_TOKEN_STATUS,
      agent_test_repos: { named: ['org/kept', 'org/new'], approved: [] },
    };
  if (url.endsWith('/hf-token') && method === 'PUT') return SAVED;
  if (url.endsWith('/hf-token') && method === 'DELETE') return HF_TOKEN_STATUS;
  if (url.endsWith('/hf-token')) return HF_TOKEN_STATUS;
  if (url.includes('/settings')) return { settings: {}, count: 0, runtime_keys: [], overrides: [] };
  return {};
}

beforeEach(() => {
  calls = [];
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? 'GET';
    calls.push({
      url,
      method,
      body: init?.body === undefined ? undefined : JSON.parse(String(init.body)),
      headers: (init?.headers ?? {}) as Record<string, string>,
    });
    return Promise.resolve(
      new Response(JSON.stringify(answer(url, method)), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const hfCalls = () => calls.filter((call) => call.url.includes('/hf-token'));

describe('[HF token card]', () => {
  it('should be drawn on the Settings page', async () => {
    render(<SettingsPage />);
    await screen.findByTestId('hf-token-card');
    expect(hfCalls()).toEqual([
      expect.objectContaining({ url: '/api/v1/hf-token', method: 'GET' }),
    ]);
  });

  it('should PUT the typed token once, then show only the mask', async () => {
    render(<HfTokenCard />);
    await screen.findByText('none');
    fireEvent.change(screen.getByTestId('hf-token-input'), { target: { value: TOKEN } });
    fireEvent.click(screen.getByTestId('hf-token-save'));
    await screen.findByText('hf_…WXYZ');
    const puts = hfCalls().filter((call) => call.method === 'PUT');
    expect(puts).toHaveLength(1);
    expect(puts[0]?.url).toBe('/api/v1/hf-token');
    expect(puts[0]?.body).toEqual({ token: TOKEN });
    expect(Object.keys(puts[0]?.headers ?? {}).map((h) => h.toLowerCase())).not.toContain(
      'x-miforge-agent',
    );
    expect(document.body.textContent).not.toContain(TOKEN);
    expect((screen.getByTestId('hf-token-input') as HTMLInputElement).value).toBe('');
    expect((screen.getByTestId('hf-token-input') as HTMLInputElement).type).toBe('password');
  });

  it('should POST the test with the repositories and show each one', async () => {
    render(<HfTokenCard />);
    await screen.findByText('none');
    fireEvent.change(screen.getByTestId('hf-token-test-repos'), {
      target: { value: 'org/closed' },
    });
    fireEvent.click(screen.getByTestId('hf-token-test'));
    await screen.findByTestId('hf-token-repo-org/closed');
    const posts = hfCalls().filter((call) => call.method === 'POST');
    expect(posts).toEqual([
      expect.objectContaining({ url: '/api/v1/hf-token/test', body: { repos: ['org/closed'] } }),
    ]);
    expect(screen.getByTestId('hf-token-repo-org/closed').textContent).toContain('gated');
  });

  it('should DELETE to clear a saved token', async () => {
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
      const method = init?.method ?? 'GET';
      calls.push({ url: String(input), method, body: undefined, headers: {} });
      const body = method === 'DELETE' ? HF_TOKEN_STATUS : SAVED;
      return Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
    });
    render(<HfTokenCard />);
    await screen.findByText('hf_…WXYZ');
    fireEvent.click(screen.getByTestId('hf-token-clear'));
    await waitFor(() => expect(hfCalls().some((call) => call.method === 'DELETE')).toBe(true));
    expect(hfCalls().filter((call) => call.method === 'DELETE')).toHaveLength(1);
  });

  it('should PUT the operator list of agent repositories once and show what the server kept', async () => {
    render(<HfTokenCard />);
    await screen.findByText('none');
    fireEvent.change(screen.getByTestId('hf-token-agent-repos'), {
      target: { value: 'org/kept, org/new' },
    });
    fireEvent.click(screen.getByTestId('hf-token-agent-repos-save'));
    await waitFor(() =>
      expect((screen.getByTestId('hf-token-agent-repos') as HTMLInputElement).value).toBe(
        'org/kept org/new',
      ),
    );
    const puts = hfCalls().filter((call) => call.method === 'PUT');
    expect(puts).toEqual([
      expect.objectContaining({
        url: '/api/v1/hf-token/test-repos',
        body: { repos: ['org/kept', 'org/new'] },
      }),
    ]);
    expect(Object.keys(puts[0]?.headers ?? {}).map((h) => h.toLowerCase())).not.toContain(
      'x-miforge-agent',
    );
  });

  it('should show the repositories approved requests allow', async () => {
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({
        url: String(input),
        method: init?.method ?? 'GET',
        body: undefined,
        headers: {},
      });
      const body = {
        ...HF_TOKEN_STATUS,
        agent_test_repos: { named: ['org/a'], approved: ['org/b'] },
      };
      return Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
    });
    render(<HfTokenCard />);
    expect((await screen.findByTestId('hf-token-agent-repos-approved')).textContent).toContain(
      'org/b',
    );
    expect((screen.getByTestId('hf-token-agent-repos') as HTMLInputElement).value).toBe('org/a');
  });
});
