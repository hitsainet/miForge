/**
 * Import a miWorkbench bundle from the start form (025 8.2, 2026-12-21; UI and MCP parity).
 *
 * Mounted through `WspRunsPage` → `WspStartForm`, with the network stubbed at `fetch`, so a
 * removed mount line, a wrong body or a lost refresh is red here.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import type { ApiResult } from '@/api/client';
import { WspRunsPage } from './WspRunsPage';
import { WspBundleImport } from './WspBundleImport';

const ok = <T,>(value: T): Promise<ApiResult<T>> => Promise.resolve({ ok: true, value });
const SHA = 'b'.repeat(64);
const ROW = {
  bundle_sha256: SHA,
  owner: 'miworkbench',
  bundle_id: 'wsb_new1',
  bundle_kind: 'linear_probe',
  model: 'm',
  layer: 3,
  sensitivity: 'not_sensitive',
};

let sent: { method: string; path: string; body: unknown }[];
let importReply: { status: number; body: unknown };
let detailStatus: string[];
let listed: unknown[];
let detailKind: string;
let detailManifest: unknown;

beforeEach(() => {
  sent = [];
  listed = [];
  detailStatus = [];
  detailKind = 'linear_probe';
  detailManifest = null;
  importReply = { status: 202, body: { ...ROW, import_status: 'pending', queued: true } };
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    const body = init?.body === undefined ? undefined : JSON.parse(String(init.body));
    sent.push({ method, path: url.pathname, body });
    const reply = (value: unknown, status = 200) =>
      new Response(JSON.stringify(value), {
        status,
        headers: { 'content-type': 'application/json' },
      });
    if (url.pathname === '/api/v1/wsp/bundles/import' && method === 'POST')
      return reply(importReply.body, importReply.status);
    if (url.pathname === '/api/v1/wsp/bundles') return reply({ bundles: listed });
    if (url.pathname === `/api/v1/wsp/bundles/${SHA}`) {
      const status = detailStatus.shift() ?? 'imported';
      return reply({
        ...ROW,
        bundle_kind: detailKind,
        import_status: status,
        import_failure:
          status === 'failed'
            ? { code: 'wsp_bundle_digest_mismatch', message: 'bytes differ' }
            : null,
        parity_device:
          status === 'imported' ? { kind: 'cuda', gpu_uuid: 'GPU-abc', name: 'RTX Test' } : null,
        manifest: detailManifest,
      });
    }
    if (url.pathname === '/api/v1/wsp/endpoints') return reply({ endpoints: [] });
    return reply({});
  }) as typeof fetch;
});

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

const imports = () =>
  sent.filter((s) => s.method === 'POST' && s.path === '/api/v1/wsp/bundles/import');
const lists = () => sent.filter((s) => s.method === 'GET' && s.path === '/api/v1/wsp/bundles');

async function openForm(): Promise<void> {
  render(
    <NavigationProvider initialScreen="wsp-runs">
      <WspRunsPage list={() => ok({ runs: [] })} readPool={() => ok(null as never)} />
    </NavigationProvider>,
  );
  fireEvent.click(await screen.findByTestId('wsp-start-open'));
  await screen.findByTestId('wsp-bundle-import');
}

function type(testId: string, value: string): void {
  fireEvent.change(screen.getByTestId(testId), { target: { value } });
}

describe('the WSP bundle import control', () => {
  it('sends owner and bundle id once, without a digest when none is typed', async () => {
    await openForm();
    type('wsp-bundle-import-id', ' wsb_new1 ');
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    await waitFor(() => expect(imports()).toHaveLength(1));
    expect(imports()[0]!.body).toEqual({ owner: 'miworkbench', bundle_id: 'wsb_new1' });
  });

  it('sends the typed digest, lower-cased, exactly once', async () => {
    await openForm();
    type('wsp-bundle-import-id', 'wsb_new1');
    type('wsp-bundle-import-sha', SHA.toUpperCase());
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    await waitFor(() => expect(imports()).toHaveLength(1));
    expect(imports()[0]!.body).toEqual({
      owner: 'miworkbench',
      bundle_id: 'wsb_new1',
      bundle_sha256: SHA,
    });
    // A second click while the import runs sends nothing more.
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    expect(imports()).toHaveLength(1);
  });

  it('refuses a malformed digest before sending', async () => {
    await openForm();
    type('wsp-bundle-import-id', 'wsb_new1');
    type('wsp-bundle-import-sha', 'abc');
    expect(screen.getByTestId('wsp-bundle-import-sha-bad')).toBeTruthy();
    expect((screen.getByTestId('wsp-bundle-import-submit') as HTMLButtonElement).disabled).toBe(
      true,
    );
  });

  it("shows the backend's refusal", async () => {
    importReply = {
      status: 404,
      body: {
        error: { code: 'wsp_bundle_not_found', message: 'No bundle wsb_gone in miWorkbench.' },
      },
    };
    await openForm();
    type('wsp-bundle-import-id', 'wsb_gone');
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    expect(await screen.findByText(/wsb_gone in miWorkbench/)).toBeTruthy();
    expect(screen.getByTestId('wsp-bundle-import-status').textContent).toBe('');
  });

  it("polls to imported and re-reads the start form's bundles", async () => {
    detailStatus = ['pending', 'imported'];
    await openForm();
    await waitFor(() => expect(lists()).toHaveLength(1));
    type('wsp-bundle-import-id', 'wsb_new1');
    listed = [{ ...ROW, import_status: 'imported' }];
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    expect((await screen.findByTestId('wsp-bundle-import-status')).textContent).toMatch(
      /Importing/,
    );
    await waitFor(
      () =>
        expect(screen.getByTestId('wsp-bundle-import-status').textContent).toMatch(
          /^Imported Linear probe wsb_new1/,
        ),
      { timeout: 6000 },
    );
    await waitFor(() => expect(lists()).toHaveLength(2));
  }, 10000);

  it('names the device the parity check ran on once imported (2026-12-27)', async () => {
    detailStatus = ['imported'];
    render(<WspBundleImport pollMs={5} />);
    type('wsp-bundle-import-id', 'wsb_new1');
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    await waitFor(() =>
      expect(screen.getByTestId('wsp-bundle-import-status').textContent).toMatch(
        /; parity checked on RTX Test GPU-abc$/,
      ),
    );
  });

  it("shows the import's failure when the row settles as failed", async () => {
    detailStatus = ['failed'];
    const seen: string[] = [];
    render(<WspBundleImport pollMs={5} onImported={(sha) => seen.push(sha)} />);
    type('wsp-bundle-import-id', 'wsb_new1');
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    expect((await screen.findByTestId('wsp-bundle-import-failure')).textContent).toBe(
      'wsp_bundle_digest_mismatch: bytes differ',
    );
    expect(seen).toEqual([]);
  });

  it('names an MLP probe bundle by its kind once imported (034 5.2)', async () => {
    detailStatus = ['imported'];
    detailKind = 'mlp_probe';
    render(<WspBundleImport pollMs={5} />);
    type('wsp-bundle-import-id', 'wsb_new1');
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    await waitFor(() =>
      expect(screen.getByTestId('wsp-bundle-import-status').textContent).toMatch(
        /^Imported MLP probe wsb_new1 /,
      ),
    );
  });

  it('names a barrier bundle with its K, kappa, delta and merge once imported (034-B 15.2)', async () => {
    detailStatus = ['imported'];
    detailKind = 'barrier_probe';
    detailManifest = {
      function: {
        kind: 'barrier_probe/v1',
        barrier: { barriers: ['pii', 'secrets'], kappa: 20, delta: 0.25, merge: 'lse' },
      },
    };
    render(<WspBundleImport pollMs={5} />);
    type('wsp-bundle-import-id', 'wsb_new1');
    fireEvent.click(screen.getByTestId('wsp-bundle-import-submit'));
    await waitFor(() =>
      expect(screen.getByTestId('wsp-bundle-import-status').textContent).toMatch(
        /^Imported Barrier probe wsb_new1 \(b{12}\): K = 2 sub-barriers \(pii, secrets\), κ = 20, δ = 0\.25, merge lse \(log-sum-exp\); parity checked on /,
      ),
    );
  });
});
