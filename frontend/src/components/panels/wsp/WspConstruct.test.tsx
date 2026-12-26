import { describe, expect, it } from 'vitest';

import { constructionLine } from './WspRunPage';
import { EMPTY_START, decodeStartDraft, draftFromRequest, startBody } from './WspStartForm';

describe('E7 construct margin and verdict', () => {
  it('sends construct_margin only for a create (session or program) with a number', () => {
    const create = { ...EMPTY_START, kind: 'create', mode: 'session', constructMargin: '0.05' };
    expect(startBody(create, undefined)['construct_margin']).toBe(0.05);
    expect('construct_margin' in startBody({ ...create, kind: 'repair' }, undefined)).toBe(false);
    // E7 K1 (2026-12-18): a program create builds from zero too, so it takes the margin.
    expect(startBody({ ...create, mode: 'program' }, undefined)['construct_margin']).toBe(0.05);
    expect('construct_margin' in startBody({ ...create, constructMargin: '' }, undefined)).toBe(
      false,
    );
  });

  it('round-trips through a stored draft and a frozen request, and old drafts still decode', () => {
    const stored = { ...EMPTY_START, kind: 'create', constructMargin: '0.1' };
    expect(decodeStartDraft(JSON.parse(JSON.stringify(stored)))?.constructMargin).toBe('0.1');
    expect(decodeStartDraft(JSON.parse(JSON.stringify(EMPTY_START)))).not.toBeNull();
    expect(draftFromRequest({ kind: 'create', construct_margin: 0.2 }).constructMargin).toBe('0.2');
  });

  it('shows the construction verdict and nothing for a repair', () => {
    expect(constructionLine({ construction: { value: 'constructed', margin: 0.05 } })).toBe(
      'Construction: constructed (margin 0.05)',
    );
    expect(constructionLine({ value: 'improved' })).toBeNull();
  });
});
