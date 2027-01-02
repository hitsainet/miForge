/**
 * Feature 027: the New run form carries the watchlist block, and a refusal of it lands against
 * the block. Removing the mount from NewRunForm, or the refusal's field mapping, turns this red.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { NewRunForm } from './NewRunForm';
import { fieldFor } from './RefusalBanner';
import { NavigationProvider } from '@/contexts/NavigationContext';

/** Minimal valid lists; this test is about the block, not the other cards. */
function answerFor(path: string): unknown {
  if (path.endsWith('/parts')) return { items: [], total: 0 };
  if (path.endsWith('/selectors')) return [];
  return {};
}

let originalFetch: typeof globalThis.fetch;
beforeEach(() => {
  originalFetch = globalThis.fetch;
  globalThis.fetch = ((input: RequestInfo | URL) =>
    Promise.resolve(
      new Response(JSON.stringify(answerFor(String(input).split('?')[0]!)), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )) as typeof globalThis.fetch;
});
afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe('[NewRunForm] watchlist block', () => {
  it('is on the form and keeps what is typed', async () => {
    render(
      <NavigationProvider initialScreen="new-run">
        <NewRunForm
          submit={(() => Promise.resolve({ ok: true, value: { run_id: 'r' } })) as never}
        />
      </NavigationProvider>,
    );
    expect(await screen.findByTestId('watchlist-block')).toBeInTheDocument();
    const name = screen.getByTestId('watchlist-name');
    fireEvent.change(name, { target: { value: 'watch' } });
    expect((screen.getByTestId('watchlist-name') as HTMLInputElement).value).toBe('watch');
  });

  it('files its refusals against the block and the stop conditions', () => {
    const refusal = (code: string) => ({ code, message: '', details: {} });
    expect(fieldFor(refusal('watchlist_block_missing'))).toBe('watchlist');
    expect(fieldFor(refusal('watchlist_concept_unknown'))).toBe('stop-conditions');
  });
});
