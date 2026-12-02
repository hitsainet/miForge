/**
 * Domain packs' Delete this version and Import part (ENH-014 PW4, FR-PW4-10, -12, -13), in both
 * themes, on the stub backend.
 */
import { expect, test } from '@playwright/test';
import { serve } from './pw4Stub';

const PACK = {
  pack_id: 'notary',
  version: '2',
  name: 'notary',
  domain: 'notary',
  parts_filled: 7,
  parts_total: 7,
  prompt_count: 40,
  runs_using: [],
  validity: {
    state: 'valid',
    missing_slots: [],
    unresolved: [],
    service_unavailable: [],
    retention_floor_missing: false,
  },
  derived_from: null,
  is_example: false,
  definition_sha256: 'd'.repeat(64),
  created_at: '2026-11-01T00:00:00+00:00',
};

test('deletes a pack version only after the confirm', async ({ page }) => {
  const written = await serve(page, {
    'GET /api/v1/packs': { status: 200, body: { packs: [PACK] } },
    'DELETE /api/v1/packs/notary/versions/2': { status: 204, body: null },
  });
  await page.goto('/#/packs');
  await page.getByRole('button', { name: 'Delete this version' }).click();
  await expect(page.getByTestId('pack-confirm-delete-notary')).toContainText('notary version 2');
  expect(written).toEqual([]);
  await page.getByRole('button', { name: 'Delete notary version 2' }).click();
  await expect(page.getByTestId('pack-confirm-delete-notary')).toHaveCount(0);
  expect(written).toEqual([
    { method: 'DELETE', path: '/api/v1/packs/notary/versions/2', body: null },
  ]);
});

test('validates a part manifest before Import is offered', async ({ page }) => {
  const written = await serve(page, {
    'GET /api/v1/parts': { status: 200, body: { items: [], total: 0 } },
    'POST /api/v1/parts/validate': {
      status: 200,
      body: {
        valid: true,
        part_kind: 'corpus',
        target_kind: 'corpus',
        content_kind: 'text',
        rendered: 'corpus/x@1',
        splits: ['train'],
        licence_classes: [],
        caveats: [],
        contract_reference: null,
      },
    },
  });
  await page.goto('/#/packs');
  await expect(page.getByTestId('part-index-empty')).not.toContainText('/api/');
  await page.getByRole('button', { name: 'Import part' }).click();
  await page.getByTestId('import-part-source').selectOption('dir');
  await page.getByTestId('import-part-locator').fill('/exports/x');
  await expect(page.getByTestId('import-part-start')).toBeDisabled();
  await page.getByTestId('import-part-manifest').fill('{"id":"x"}');
  await page.getByRole('button', { name: 'Validate the manifest' }).click();
  await expect(page.getByTestId('import-part-start')).toBeEnabled();
  expect(written).toEqual([
    { method: 'POST', path: '/api/v1/parts/validate', body: { manifest: { id: 'x' } } },
  ]);
});
