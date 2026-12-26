/**
 * Packs, parts and Onboard actions (ENH-014 PW4; FR-PW4-10 to FR-PW4-14).
 *
 * Through the mounted `App` and the real `api/client.ts`, with `fetch` stubbed at the HTTP
 * boundary, so removing an action from its screen or its call line turns this red. Each write
 * is asserted by method, path, body and count; a delete is asserted absent until confirmed and
 * absent on "Keep it".
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { App } from '@/App';
import { ThemeProvider } from '@/contexts/ThemeContext';

interface Sent {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
}

let sent: Sent[];
let answers: Record<string, () => Response>;
let gets: string[];
let drafts: Record<string, unknown>[];

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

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

function draftRow(id: string, name: string | null, updated: string): Record<string, unknown> {
  return {
    draft_id: id,
    name,
    version: '1',
    domain: null,
    current_step: 2,
    step_count: 7,
    step_states: { '1': 'done', '2': 'current' },
    slots: {
      prompt_set: null,
      corpus: null,
      preference_pairs: null,
      selector_config: null,
      grader_config: null,
      test_set: null,
      retention_set: null,
    },
    created_at: updated,
    updated_at: updated,
    last_dry_run: null,
  };
}

beforeEach(() => {
  window.localStorage.clear();
  sent = [];
  gets = [];
  answers = {};
  drafts = [
    draftRow('draft-a', 'notary draft', '2026-11-30T10:00:00+00:00'),
    draftRow('draft-b', null, '2026-11-29T10:00:00+00:00'),
  ];
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), 'http://local');
    const method = (init?.method ?? 'GET').toUpperCase();
    if (method !== 'GET') {
      sent.push({
        method,
        path: url.pathname,
        body: init?.body === undefined ? null : JSON.parse(String(init.body)),
      });
      const answer = answers[`${method} ${url.pathname}`];
      return Promise.resolve(answer === undefined ? json({}, 500) : answer());
    }
    gets.push(url.pathname);
    if (url.pathname === '/api/v1/packs') return Promise.resolve(json({ packs: [PACK] }));
    if (url.pathname === '/api/v1/parts') return Promise.resolve(json({ items: [], total: 0 }));
    if (url.pathname === '/api/v1/pack-drafts') return Promise.resolve(json({ drafts }));
    const draft = /^\/api\/v1\/pack-drafts\/([^/]+)$/.exec(url.pathname);
    if (draft !== null) {
      const row = drafts.find((d) => d['draft_id'] === draft[1]);
      return Promise.resolve(row === undefined ? json({}, 404) : json(row));
    }
    return Promise.resolve(json({}));
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

const open = (screenId: 'packs' | 'onboard', params: Record<string, string> = {}) =>
  render(
    <ThemeProvider initialTheme="dark">
      <App initialScreen={screenId} initialParams={params} />
    </ThemeProvider>,
  );

describe('[PackVersionActions] Delete this version (FR-PW4-10)', () => {
  it('should send one DELETE only after the confirm, naming the pack and version', async () => {
    answers['DELETE /api/v1/packs/notary/versions/2'] = () => new Response(null, { status: 204 });
    open('packs');
    fireEvent.click(await screen.findByTestId('pack-delete-open-notary'));
    const confirm = screen.getByTestId('pack-confirm-delete-notary');
    expect(confirm.textContent).toContain('notary version 2');
    expect(sent).toEqual([]);
    const before = gets.filter((path) => path === '/api/v1/packs').length;
    fireEvent.click(screen.getByTestId('pack-delete-confirm-notary'));
    await waitFor(() =>
      expect(gets.filter((path) => path === '/api/v1/packs').length).toBe(before + 1),
    );
    expect(sent).toEqual([
      { method: 'DELETE', path: '/api/v1/packs/notary/versions/2', body: null },
    ]);
  });

  it('should send nothing on Keep it', async () => {
    open('packs');
    fireEvent.click(await screen.findByTestId('pack-delete-open-notary'));
    fireEvent.click(screen.getByTestId('pack-delete-cancel-notary'));
    expect(screen.queryByTestId('pack-confirm-delete-notary')).toBeNull();
    expect(sent).toEqual([]);
  });

  it('should show the E11 refusal pack_in_use by name', async () => {
    answers['DELETE /api/v1/packs/notary/versions/2'] = () =>
      json(
        {
          error: {
            code: 'pack_in_use',
            message: 'Run run-a cites notary@2.',
            details: { runs: ['run-a'] },
          },
        },
        409,
      );
    open('packs');
    fireEvent.click(await screen.findByTestId('pack-delete-open-notary'));
    fireEvent.click(screen.getByTestId('pack-delete-confirm-notary'));
    expect((await screen.findByTestId('pack-action-failure-notary')).textContent).toContain(
      'pack_in_use',
    );
    expect(sent).toHaveLength(1);
  });
});

describe('[PackVersionActions] Clone (FR-PW4-11)', () => {
  it('should send one clone POST with the new name and version as the route takes them', async () => {
    answers['POST /api/v1/packs/notary/versions/2/clone'] = () =>
      json({ ...PACK, pack_id: 'notary-b', name: 'notary-b', version: '3' }, 201);
    open('packs');
    fireEvent.click(await screen.findByTestId('pack-clone-open-notary'));
    expect(screen.getByTestId('pack-clone-confirm-notary')).toBeDisabled();
    fireEvent.change(screen.getByTestId('pack-clone-into-notary'), {
      target: { value: 'notary-b' },
    });
    fireEvent.change(screen.getByTestId('pack-clone-version-notary'), { target: { value: '3' } });
    fireEvent.click(screen.getByTestId('pack-clone-confirm-notary'));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent).toEqual([
      {
        method: 'POST',
        path: '/api/v1/packs/notary/versions/2/clone',
        body: { into: 'notary-b', version: '3' },
      },
    ]);
  });

  it('should leave the version out when none is entered (the route defaults it)', async () => {
    answers['POST /api/v1/packs/notary/versions/2/clone'] = () =>
      json({ ...PACK, pack_id: 'notary-b' }, 201);
    open('packs');
    fireEvent.click(await screen.findByTestId('pack-clone-open-notary'));
    fireEvent.change(screen.getByTestId('pack-clone-into-notary'), {
      target: { value: 'notary-b' },
    });
    fireEvent.click(screen.getByTestId('pack-clone-confirm-notary'));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]!.body).toEqual({ into: 'notary-b' });
  });
});

const VALID_MANIFEST = { schema: 'midataworks.dataset-version/v1', id: 'x' };

describe('[ImportPartDialog] validate before import (FR-PW4-12, FR-PW4-13)', () => {
  const VALID = {
    valid: true,
    part_kind: 'corpus',
    target_kind: 'corpus',
    content_kind: 'text',
    rendered: 'corpus/x@1',
    splits: ['train'],
    licence_classes: [],
    caveats: [],
    contract_reference: null,
  };

  async function openDialog(): Promise<void> {
    open('packs');
    fireEvent.click(await screen.findByTestId('import-part-toggle'));
  }

  it('should name the dialog, not a route, in the empty part index', async () => {
    open('packs');
    const empty = await screen.findByTestId('part-index-empty');
    expect(empty.textContent).toContain('Import part');
    expect(empty.textContent).not.toContain('/api/');
  });

  it('should send one validate, then one import with the dialog fields only', async () => {
    answers['POST /api/v1/parts/validate'] = () => json(VALID);
    answers['POST /api/v1/parts/import'] = () =>
      json(
        { job_id: 'job-1', source: 'dir', locator: '/exports/x', poll: '/api/v1/jobs/job-1' },
        202,
      );
    await openDialog();
    fireEvent.change(screen.getByTestId('import-part-source'), { target: { value: 'dir' } });
    fireEvent.change(screen.getByTestId('import-part-locator'), {
      target: { value: '/exports/x' },
    });
    // Import is off until the manifest validates.
    expect(screen.getByTestId('import-part-start')).toBeDisabled();
    fireEvent.change(screen.getByTestId('import-part-manifest'), {
      target: { value: JSON.stringify(VALID_MANIFEST) },
    });
    fireEvent.click(screen.getByTestId('import-part-validate'));
    await screen.findByTestId('import-part-valid');
    fireEvent.click(screen.getByTestId('import-part-start'));
    await screen.findByTestId('import-part-queued');
    expect(sent).toEqual([
      { method: 'POST', path: '/api/v1/parts/validate', body: { manifest: VALID_MANIFEST } },
      {
        method: 'POST',
        path: '/api/v1/parts/import',
        body: {
          source: 'dir',
          locator: '/exports/x',
          recorded_source: 'midataworks_contract',
          wait: false,
        },
      },
    ]);
  });

  it('should keep Import off for an invalid manifest and list every failure', async () => {
    answers['POST /api/v1/parts/validate'] = () =>
      json(
        {
          error: {
            code: 'dataset_version_invalid',
            message: 'This is not a conformant document.',
            details: {
              error_count: 2,
              errors: [
                { instance_path: '/id', schema_keyword: 'pattern', message: 'bad id' },
                { instance_path: '', schema_keyword: 'required', message: "'splits' is required" },
              ],
            },
          },
        },
        422,
      );
    await openDialog();
    fireEvent.change(screen.getByTestId('import-part-source'), { target: { value: 'dir' } });
    fireEvent.change(screen.getByTestId('import-part-locator'), { target: { value: '/e' } });
    fireEvent.change(screen.getByTestId('import-part-manifest'), {
      target: { value: JSON.stringify(VALID_MANIFEST) },
    });
    fireEvent.click(screen.getByTestId('import-part-validate'));
    const list = await screen.findByTestId('import-part-failures');
    expect(within(list).getAllByRole('listitem')).toHaveLength(2);
    expect(list.textContent).toContain('/id');
    expect(list.textContent).toContain('required');
    expect(screen.getByTestId('import-part-start')).toBeDisabled();
    expect(sent.map((row) => row.path)).toEqual(['/api/v1/parts/validate']);
  });

  it('should turn Import off again when the manifest is edited after Validate', async () => {
    answers['POST /api/v1/parts/validate'] = () => json(VALID);
    await openDialog();
    fireEvent.change(screen.getByTestId('import-part-source'), { target: { value: 'dir' } });
    fireEvent.change(screen.getByTestId('import-part-locator'), { target: { value: '/e' } });
    fireEvent.change(screen.getByTestId('import-part-manifest'), {
      target: { value: JSON.stringify(VALID_MANIFEST) },
    });
    fireEvent.click(screen.getByTestId('import-part-validate'));
    await screen.findByTestId('import-part-valid');
    expect(screen.getByTestId('import-part-start')).toBeEnabled();
    fireEvent.change(screen.getByTestId('import-part-manifest'), {
      target: { value: JSON.stringify({ ...VALID_MANIFEST, id: 'y' }) },
    });
    expect(screen.getByTestId('import-part-start')).toBeDisabled();
  });

  it('should send nothing for a manifest that is not JSON', async () => {
    await openDialog();
    fireEvent.change(screen.getByTestId('import-part-manifest'), { target: { value: '{nope' } });
    fireEvent.click(screen.getByTestId('import-part-validate'));
    expect(await screen.findByTestId('import-part-parse-error')).toBeInTheDocument();
    expect(sent).toEqual([]);
  });
});

describe('[SavedDrafts] open and delete (FR-PW4-14)', () => {
  it('should list the saved drafts, newest first, with the one on screen marked', async () => {
    open('onboard', { draftId: 'draft-a' });
    const rows = await screen.findByTestId('saved-drafts-rows');
    const items = within(rows).getAllByRole('listitem');
    expect(items[0]!.getAttribute('data-testid')).toBe('saved-draft-draft-a');
    expect(screen.getByTestId('saved-draft-current-draft-a')).toBeInTheDocument();
    expect(screen.queryByTestId('saved-draft-delete-draft-a')).toBeNull();
  });

  it('should open the chosen draft and create none', async () => {
    open('onboard', { draftId: 'draft-a' });
    fireEvent.click(await screen.findByTestId('saved-draft-open-draft-b'));
    await waitFor(() => expect(gets).toContain('/api/v1/pack-drafts/draft-b'));
    await screen.findByTestId('saved-draft-current-draft-b');
    // No POST /pack-drafts: the orphan-draft defect does not come back.
    expect(sent).toEqual([]);
  });

  it('should send one DELETE only after the confirm, and nothing on Keep it', async () => {
    answers['DELETE /api/v1/pack-drafts/draft-b'] = () => {
      drafts = drafts.filter((d) => d['draft_id'] !== 'draft-b');
      return new Response(null, { status: 204 });
    };
    open('onboard', { draftId: 'draft-a' });
    fireEvent.click(await screen.findByTestId('saved-draft-delete-draft-b'));
    fireEvent.click(screen.getByTestId('saved-draft-keep'));
    expect(sent).toEqual([]);
    fireEvent.click(screen.getByTestId('saved-draft-delete-draft-b'));
    expect(screen.getByTestId('saved-draft-confirm').textContent).toContain('draft-b');
    fireEvent.click(screen.getByTestId('saved-draft-confirm-delete'));
    await waitFor(() => expect(screen.queryByTestId('saved-draft-draft-b')).toBeNull());
    expect(sent).toEqual([{ method: 'DELETE', path: '/api/v1/pack-drafts/draft-b', body: null }]);
  });
});
