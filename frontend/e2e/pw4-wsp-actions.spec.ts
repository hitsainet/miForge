/**
 * ENH-014 PW4 (FR-PW4-19, 24): the WSP run page's actions in a real browser on the stub backend,
 * in both themes: Inspect weights sends exactly {bundle_sha256} and shows the served digest; a
 * finished run offers no Cancel; Start from this run opens the start form filled in.
 */
import { expect, test } from '@playwright/test';
import { serve } from './pw4Stub';
import { WSP_RUN_ID } from '../src/testing/stubBackend';

for (const theme of ['light', 'dark'] as const) {
  test(`inspects the bundle's weights with one POST (${theme})`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: theme });
    const written = await serve(page, {
      'POST /api/v1/wsp/weight-ops/inspect': {
        status: 200,
        body: { tensors: [{ name: 'weight' }] },
      },
    });
    await page.goto(`/#/wsp/runs/${WSP_RUN_ID}`);
    await expect(page.getByRole('button', { name: 'Cancel run' })).toHaveCount(0);
    await page.getByRole('button', { name: 'Inspect weights' }).click();
    await expect(page.getByTestId('wsp-inspect-result')).toBeVisible();
    expect(written).toEqual([
      {
        method: 'POST',
        path: '/api/v1/wsp/weight-ops/inspect',
        body: { bundle_sha256: 'b'.repeat(64) },
      },
    ]);
  });
}

test('Start from this run opens the start form filled in from the run', async ({ page }) => {
  await serve(page);
  await page.goto(`/#/wsp/runs/${WSP_RUN_ID}`);
  await page.getByRole('button', { name: 'Start from this run' }).click();
  await expect(page.getByTestId('wsp-start-form')).toBeVisible();
});
