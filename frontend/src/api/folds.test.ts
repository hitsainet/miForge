/**
 * 026 FTASKS 4.1: the phase call is one POST to the phase route, the first floor carrying the
 * prompt set and a later phase no body; the read is one GET of the fold.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { getFold, listFolds, planFold, requestFold, runFoldPhase } from './folds';

const originalFetch = globalThis.fetch;

function capture(): ReturnType<typeof vi.fn> {
  const spy = vi.fn(
    async () =>
      new Response(JSON.stringify({}), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
  );
  globalThis.fetch = spy as unknown as typeof fetch;
  return spy;
}

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe('fold phase calls', () => {
  it('posts the first floor with its prompt set to the phase route', async () => {
    const spy = capture();
    const body = { prompts: [{ text: 'a', token_ids: [1] }], dataset_version_id: 'dv1' };
    await runFoldPhase('fold_aaaaaaaaaaaa', 'floor', body);
    expect(spy).toHaveBeenCalledTimes(1);
    const [url, init] = spy.mock.calls[0] as [string, RequestInit];
    expect(String(url)).toMatch(/\/api\/v1\/folds\/fold_aaaaaaaaaaaa\/phases\/floor$/);
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual(body);
  });

  it('posts a later phase with no body, and reads the fold with one GET', async () => {
    const spy = capture();
    await runFoldPhase('fold_aaaaaaaaaaaa', 'reference', null);
    await getFold('fold_aaaaaaaaaaaa');
    const [url, init] = spy.mock.calls[0] as [string, RequestInit];
    expect(String(url)).toMatch(/\/folds\/fold_aaaaaaaaaaaa\/phases\/reference$/);
    expect(init.body ?? null).toBeNull();
    const [readUrl, readInit] = spy.mock.calls[1] as [string, RequestInit];
    expect(String(readUrl)).toMatch(/\/api\/v1\/folds\/fold_aaaaaaaaaaaa$/);
    expect(readInit.method ?? 'GET').toBe('GET');
  });
});

describe('fold request calls (review 2, finding 7)', () => {
  const body = {
    base_checkpoint: 'base-run:5',
    lens_slug: 'l',
    intervention_record_id: 'r',
    profile_id: 'p',
  };

  it('requests a fold with one POST to /folds and the closed body', async () => {
    const spy = capture();
    await requestFold(body);
    expect(spy).toHaveBeenCalledTimes(1);
    const [url, init] = spy.mock.calls[0] as [string, RequestInit];
    expect(String(url)).toMatch(/\/api\/v1\/folds$/);
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual(body);
  });

  it('plans with one POST to /folds/plan', async () => {
    const spy = capture();
    await planFold({
      pack_id: 'pk_1',
      lens_slug: 'l',
      intervention_record_id: 'r',
      profile_id: 'p',
    });
    const [url, init] = spy.mock.calls[0] as [string, RequestInit];
    expect(String(url)).toMatch(/\/api\/v1\/folds\/plan$/);
    expect(JSON.parse(String(init.body))).toEqual({
      pack_id: 'pk_1',
      lens_slug: 'l',
      intervention_record_id: 'r',
      profile_id: 'p',
    });
    expect(listFolds).toBeTypeOf('function');
  });
});
