/**
 * New run's Acquire only (ENH-014 PW4, FR-PW4-9), in both themes, on the stub backend: one POST
 * /runs carrying the acquisition fields only. The provider and source checks are pinned by
 * `RunChecks.test.tsx`; this spec proves the screen as built carries the load check.
 */
import { expect, test } from '@playwright/test';
import { serve } from './pw4Stub';

test('sends the acquisition fields only to POST /runs and shows the summary', async ({ page }) => {
  const written = await serve(page, {
    'POST /api/v1/runs': {
      status: 202,
      body: {
        run_id: 'run-load',
        acquisition: {
          mode: 'load',
          source: {
            path: null,
            repo: null,
            revision_requested: null,
            revision_resolved: null,
            architecture: null,
          },
          mode_available: true,
          mode_unavailable_reason: null,
          seed: null,
        },
        optimizer: { name: 'adamw', state_precision: '8bit', config_hash: 'c'.repeat(64) },
        run_config: {},
        gpu: { request: 'auto', uuid: null, name: null },
      },
    },
  });
  await page.goto('/#/runs/new');
  await page.getByTestId('run-id-field').fill('run-load');
  await page.getByTestId('acquire-only-start').click();
  await expect(page.getByTestId('acquire-only-summary')).toContainText('run-load');
  expect(written).toEqual([{ method: 'POST', path: '/api/v1/runs', body: { run_id: 'run-load' } }]);
});
