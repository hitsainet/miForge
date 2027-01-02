/**
 * Onboard's Saved drafts (ENH-014 PW4, FR-PW4-14), in both themes, on the stub backend: Open
 * reads the chosen draft and creates none.
 */
import { expect, test } from '@playwright/test';
import { DRAFT_ID, draftRecord } from '../src/testing/stubBackend';
import { serve } from './pw4Stub';

test('opens another saved draft without creating one', async ({ page }) => {
  const other = { ...draftRecord(), draft_id: 'draft-2', name: 'other draft' };
  const written = await serve(page, {
    'GET /api/v1/pack-drafts': { status: 200, body: { drafts: [draftRecord(), other] } },
    'GET /api/v1/pack-drafts/draft-2': { status: 200, body: other },
  });
  await page.goto(`/#/packs/onboard?draftId=${DRAFT_ID}`);
  await page.getByTestId('saved-draft-open-draft-2').click();
  await expect(page.getByTestId('saved-draft-current-draft-2')).toBeVisible();
  expect(written.filter((row) => row.method === 'POST')).toEqual([]);
});
