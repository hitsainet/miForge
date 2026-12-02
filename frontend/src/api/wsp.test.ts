/**
 * The WSP runs client's routes, by URL, method and call count (fix 2026-11-20).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  WSP_RUNS_LIMIT,
  fetchWspRun,
  fetchWspTranscript,
  isWspRunId,
  listWspRuns,
  stackCandidateLineage,
} from './wsp';

let calls: { url: string; method: string }[] = [];

beforeEach(() => {
  calls = [];
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
    calls.push({ url: String(input), method: init?.method ?? 'GET' });
    return Promise.resolve(
      new Response(JSON.stringify({ runs: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  });
});

afterEach(() => vi.unstubAllGlobals());

describe('[wsp client]', () => {
  it('should GET the WSP run list once, at the route maximum', async () => {
    await listWspRuns();
    expect(calls).toEqual([{ url: `/api/v1/wsp/runs?limit=${WSP_RUNS_LIMIT}`, method: 'GET' }]);
    expect(WSP_RUNS_LIMIT).toBe(200);
  });

  it('should GET one run and its transcript, the id encoded', async () => {
    await fetchWspRun('wsp_0123456789ab');
    await fetchWspTranscript('wsp_0123456789ab');
    expect(calls).toEqual([
      { url: '/api/v1/wsp/runs/wsp_0123456789ab', method: 'GET' },
      { url: '/api/v1/wsp/runs/wsp_0123456789ab/transcript', method: 'GET' },
    ]);
  });

  it('should tell a WSP run id from a training run id', () => {
    expect(isWspRunId('wsp_7a1a707d2cf8')).toBe(true);
    for (const id of ['run-a', 'wsp_7A1A707D2CF8', 'wsp_7a1a707d2cf', 'xwsp_7a1a707d2cf8', '']) {
      expect(isWspRunId(id), id).toBe(false);
    }
  });
});

// Train PW4 review (control U15): the screen showed only digests, so a stack call that kept the
// inline stacked patch (up to the route's size) in the page's state passed every test.
describe('[wsp client] stackCandidateLineage', () => {
  it('should keep only no_change and the digests of the stacked patch', async () => {
    vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/patches/stack')) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              no_change: false,
              patch: { patch_json: 'INLINE', edit_npz_base64: 'AAAA' },
              patch_sha256: '3'.repeat(64),
              content_sha256: '4'.repeat(64),
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          ),
        );
      }
      return Promise.resolve(new Response(new Uint8Array([1, 2, 3]), { status: 200 }));
    });
    const step = (id: string) => ({
      candidate_id: id,
      run_id: 'r',
      parent: { kind: 'bundle', ref: 'b'.repeat(64) },
      patch_sha256: '1'.repeat(64),
    });
    const result = await stackCandidateLineage({
      candidate_id: 'wspc_0000000000a2',
      bundle_sha256: 'b'.repeat(64),
      steps: [step('wspc_0000000000a1'), step('wspc_0000000000a2')],
    });
    expect(result).toEqual({
      ok: true,
      value: { no_change: false, patch_sha256: '3'.repeat(64), content_sha256: '4'.repeat(64) },
    });
  });
});
