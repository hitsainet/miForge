/**
 * A checkpoint's Verify weights and Branch from here (ENH-014 PW4, FR-PW4-5, -6), in both
 * themes, on the stub backend's one-checkpoint forest (`run-a`, step 40).
 */
import { expect, test } from '@playwright/test';
import { serve } from './pw4Stub';

const NAME = 'run-a/step-40';

test('verifies a checkpoint with one POST and shows the digests', async ({ page }) => {
  const written = await serve(page, {
    'POST /api/v1/runs/run-a/checkpoints/40/verify': {
      status: 200,
      body: {
        run_id: 'run-a',
        step: 40,
        match: true,
        expected: 'e'.repeat(64),
        actual: 'e'.repeat(64),
      },
    },
  });
  await page.goto('/#/checkpoints');
  const row = page.locator('[data-testid^="tree-row-"]').first();
  await row.getByRole('button', { name: 'Verify weights' }).click();
  await expect(row.locator('[data-testid^="verify-result-"]')).toBeVisible();
  expect(written).toEqual([
    { method: 'POST', path: '/api/v1/runs/run-a/checkpoints/40/verify', body: null },
  ]);
});

test('plans a branch and opens New run with resume_from filled in', async ({ page }) => {
  const written = await serve(page, {
    'POST /api/v1/runs/run-a/checkpoints/40/branch': {
      status: 200,
      body: {
        plan: {
          run_id: 'run-b',
          source_run_id: 'run-a',
          step: 40,
          name: 'm:run-a:step-40',
          parent: NAME,
          base_model: 'm',
          is_branch: true,
          directory: '/d',
          weights_sha256: 'a'.repeat(64),
          optimizer: { state: 'fresh', reason: 'branch_has_new_run_id' },
          steps_with_trainer_state: [],
          config_hash_changed: null,
        },
        next_steps: [],
      },
    },
  });
  await page.goto('/#/checkpoints');
  const row = page.locator('[data-testid^="tree-row-"]').first();
  await row.getByRole('button', { name: 'Branch from here' }).click();
  await row.getByLabel('New run identifier').fill('run-b');
  await row.getByRole('button', { name: 'Plan the branch' }).click();
  await row.getByRole('button', { name: 'Define it in New run' }).click();
  await expect(page.getByTestId('branch-resume-from')).toContainText('run-a');
  await expect(page.getByTestId('submitted-body')).toContainText('"resume_from"');
  expect(written).toEqual([
    {
      method: 'POST',
      path: '/api/v1/runs/run-a/checkpoints/40/branch',
      body: { run_id: 'run-b' },
    },
  ]);
});
