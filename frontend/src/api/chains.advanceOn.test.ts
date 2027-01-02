/**
 * Feature 027: a chain never advances on watchlist_limit. The run is stopped because a concept's
 * score crossed its bound, which is the outcome a chain must not build on; the backend's
 * NEVER_ADVANCES holds it, and the form's list must not offer it.
 */
import { describe, expect, it } from 'vitest';
import { ADVANCE_ON } from './chains';

describe('ADVANCE_ON', () => {
  it('is unchanged by 027 and never offers watchlist_limit', () => {
    expect([...ADVANCE_ON]).toEqual(['step_count', 'test_threshold', 'loss_plateau']);
    expect(ADVANCE_ON).not.toContain('watchlist_limit');
  });
});
