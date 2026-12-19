/**
 * The run view's Cancel run (ENH-014 PW4, FR-PW4-1), in both themes, on the stub backend: one
 * POST with no body, and the stop-requested line after the 202. Removing the action from
 * `RunViewPage` takes this spec down.
 */
import { expect, test } from '@playwright/test';
import { serve } from './pw4Stub';

const RUNNING = {
  run_id: 'run-a',
  status: 'running',
  run_type: 'change',
  last_step: 40,
  cancel_requested_at: null,
  failure_code: null,
  heartbeat: {
    heartbeat_at: '2026-10-17T00:00:00+00:00',
    age_seconds: 12,
    longest_gap_seconds: 180,
    lapse_threshold_seconds: 900,
    lapsed: false,
  },
};

test('cancels a running run with one POST and shows the stop as requested', async ({ page }) => {
  let cancelled = false;
  const written = await serve(page, {
    get 'GET /api/v1/runs/run-a'() {
      return {
        status: 200,
        body: cancelled
          ? { ...RUNNING, cancel_requested_at: '2026-11-30T15:00:00+00:00' }
          : RUNNING,
      };
    },
    get 'POST /api/v1/runs/run-a/cancel'() {
      cancelled = true;
      return {
        status: 202,
        body: {
          run_id: 'run-a',
          cancel_pending: true,
          cancel_requested_at: '2026-11-30T15:00:00+00:00',
          collapsed: false,
        },
      };
    },
  });
  await page.goto('/#/runs/run-a');
  await page.getByRole('button', { name: 'Cancel run' }).click();
  await expect(page.getByText(/A stop was requested at/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Cancel run' })).toHaveCount(0);
  expect(written).toEqual([{ method: 'POST', path: '/api/v1/runs/run-a/cancel', body: null }]);
});

test('offers no Cancel run for a run that has ended', async ({ page }) => {
  await serve(page, {
    'GET /api/v1/runs/run-a': { status: 200, body: { ...RUNNING, status: 'completed' } },
  });
  await page.goto('/#/runs/run-a');
  await expect(page.getByTestId('run-liveness')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Cancel run' })).toHaveCount(0);
});
