/**
 * The stub backend for the ENH-014 PW4 specs: `answer()` from `src/testing/stubBackend`, plus
 * per-spec overrides, and every write request recorded (method, path, body) so a spec asserts
 * the exact request a click sends. Socket.IO is refused, as in the other specs.
 */
import type { Page, Route } from '@playwright/test';
import { answer } from '../src/testing/stubBackend';

export interface Written {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
}

export type Overrides = Readonly<
  Record<string, { readonly status: number; readonly body: unknown } | undefined>
>;

/** Route `/api/**` to the stub; `overrides` is keyed `"METHOD /path"`. Returns the writes. */
export async function serve(page: Page, overrides: Overrides = {}): Promise<Written[]> {
  const written: Written[] = [];
  await page.route('**/socket.io/**', (route) => route.abort());
  await page.route('**/api/**', (route: Route) => {
    const request = route.request();
    const method = request.method();
    const path = decodeURIComponent(new URL(request.url()).pathname);
    if (method !== 'GET') {
      const raw = request.postData();
      written.push({ method, path, body: raw === null ? null : JSON.parse(raw) });
    }
    const chosen = overrides[`${method} ${path}`] ?? answer(method, path);
    if (chosen.status === 204) return route.fulfill({ status: 204, body: '' });
    return route.fulfill({
      status: chosen.status,
      contentType: 'application/json',
      body: JSON.stringify(chosen.body),
    });
  });
  return written;
}
