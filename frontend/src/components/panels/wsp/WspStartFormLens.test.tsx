/**
 * Feature 025 (FR-025.18; FTASKS 5.1): the start form for a J-Lens bundle. A `jlens_layers`
 * bundle offers inspect and repair only; each lens kind offers its own observation tools and no
 * other; a `jlens_layers` repair takes a target weights identity, sent only when it parses; the
 * body carries exactly what the operator picked; a run's request prefills them back.
 */
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup } from '@testing-library/react';
import type { WspBundleRow } from '@/api/wsp';
import {
  EMPTY_START,
  KINDS_BY_BUNDLE,
  KIND_TOOLS,
  decodeStartDraft,
  draftFromRequest,
  startBody,
  targetIdentityProblem,
} from './WspStartForm';

afterEach(cleanup);

const row = (kind: string): WspBundleRow =>
  ({
    bundle_sha256: 'b'.repeat(64),
    owner: 'miworkbench',
    bundle_id: `wsb_${kind}`,
    bundle_kind: kind,
    model: 'm',
    layer: 2,
    sensitivity: 'not_sensitive',
    import_status: 'imported',
  }) as WspBundleRow;

const IDENTITY = { model: 'Org/Model', revision: 'a'.repeat(40) };

describe('WspStartForm for J-Lens bundles', () => {
  it('offers the kind-allowed operations and tools', () => {
    expect(KINDS_BY_BUNDLE['jlens_layers']).toEqual(['inspect', 'repair']);
    expect(KINDS_BY_BUNDLE['jlens_watchlist']).toBeUndefined();
    expect(KIND_TOOLS['jlens_layers']?.map((t) => t.name)).toEqual(['lens_fidelity']);
    expect(KIND_TOOLS['jlens_watchlist']?.map((t) => t.name)).toEqual([
      'watchlist_rates',
      'direction_overlap',
    ]);
    expect(KIND_TOOLS['linear_probe']?.map((t) => t.name)).not.toContain('lens_fidelity');
  });

  it('sends the lens tools and a parsed target identity on a layers repair', () => {
    const draft = {
      ...EMPTY_START,
      kind: 'repair',
      observationTools: ['lens_fidelity', 'watchlist_rates'],
      targetIdentity: JSON.stringify(IDENTITY),
    };
    const body = startBody(draft, row('jlens_layers'));
    expect(body['observation_tools']).toEqual(['lens_fidelity']);
    expect(body['target_weights_identity']).toEqual(IDENTITY);
  });

  it('sends no target identity on inspect, on a watchlist, or when it does not parse', () => {
    const base = { ...EMPTY_START, targetIdentity: JSON.stringify(IDENTITY) };
    expect(startBody({ ...base, kind: 'inspect' }, row('jlens_layers'))).not.toHaveProperty(
      'target_weights_identity',
    );
    expect(startBody({ ...base, kind: 'repair' }, row('jlens_watchlist'))).not.toHaveProperty(
      'target_weights_identity',
    );
    const broken = { ...EMPTY_START, kind: 'repair', targetIdentity: '{not json' };
    expect(startBody(broken, row('jlens_layers'))).not.toHaveProperty('target_weights_identity');
    expect(targetIdentityProblem('{not json')).toMatch(/not valid JSON/);
    expect(targetIdentityProblem('[1]')).toMatch(/JSON object/);
    expect(targetIdentityProblem('')).toBeNull();
  });

  it('sends no lens tool for a probe bundle', () => {
    const body = startBody(
      { ...EMPTY_START, observationTools: ['lens_fidelity'] },
      row('linear_probe'),
    );
    expect(body).not.toHaveProperty('observation_tools');
  });

  it('keeps the lens fields through the stored draft and Start from this run', () => {
    const draft = {
      ...EMPTY_START,
      observationTools: ['watchlist_rates'],
      targetIdentity: '{"model":"x"}',
    };
    expect(decodeStartDraft(JSON.parse(JSON.stringify(draft)))).toEqual(draft);
    const back = draftFromRequest({
      kind: 'repair',
      observation_tools: [{ name: 'lens_fidelity', version: '1', cost: 1 }],
      target_weights_identity: IDENTITY,
    });
    expect(back.observationTools).toEqual(['lens_fidelity']);
    expect(JSON.parse(back.targetIdentity ?? '')).toEqual(IDENTITY);
  });
});
