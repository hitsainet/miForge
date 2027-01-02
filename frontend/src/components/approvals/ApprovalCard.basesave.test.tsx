/**
 * Saving a base model files its own action, base_save (operator option A, 2026-12-25; it was
 * gpu_start): the card names it in its own words and its approve button says what it does.
 * Requests filed before keep gpu_start and its words.
 */
import { describe, expect, it } from 'vitest';
import { ACTION_LABEL, APPROVE_LABEL, actionLabel } from './ApprovalCard';

describe('base_save approval', () => {
  it('has its own words and approve button', () => {
    expect(ACTION_LABEL.base_save).toBe('Save a base model as a checkpoint');
    expect(APPROVE_LABEL.base_save).toBe('Approve and save base');
    expect(actionLabel('base_save')).not.toBe('base_save');
  });

  it('labels every action it names on both maps', () => {
    expect(Object.keys(APPROVE_LABEL).sort()).toEqual(Object.keys(ACTION_LABEL).sort());
  });
});
