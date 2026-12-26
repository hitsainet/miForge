/**
 * ENH-014 PW4 (FR-PW4-15, 16): the Chains screen is in the navigation and opens on the stub
 * backend in both themes; with no stage built, Create and start stays disabled and nothing is sent.
 */
import { expect, test } from '@playwright/test';
import { serve } from './pw4Stub';

for (const theme of ['light', 'dark'] as const) {
  test(`opens Chains from the navigation and sends nothing unasked (${theme})`, async ({
    page,
  }) => {
    await page.emulateMedia({ colorScheme: theme });
    const written = await serve(page);
    await page.goto('/#/runs');
    await page.getByRole('button', { name: 'Chains', exact: true }).first().click();
    await expect(page.getByTestId('chain-list')).toBeVisible();
    await expect(page.getByTestId('chain-create')).toBeDisabled();
    expect(written).toEqual([]);
  });
}
