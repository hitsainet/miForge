/**
 * 026 review 2, finding 4 (FR-026.14 AC): the unproven/failed mark shows on the checkpoint and tree
 * screens. Stubbed at `fetch`, the HTTP boundary, so the wire field is what reaches the screen:
 *
 * - the tree screen: each node (`GET /api/v1/tree` -> `TreeNode`), and its opened manifest;
 * - the checkpoint screen: the run view's manifest panel (`GET /runs/{id}/checkpoints/{step}`).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import { CheckpointTreePage } from '@/components/panels/tree/CheckpointTreePage';
import { CheckpointManifestPanel } from '@/components/panels/run/ManifestView';
import { asFoldEquivalence } from '@/api/folds';
import { FoldMark } from './FoldMark';

const FOLD = 'base:fold_aaaaaaaaaaaa:step-0';
const CONTROL = 'base:fold_cccccccccccc:step-0';
const PLAIN = 'base:base-run:step-5';

function node(name: string, runId: string, step: number, mark: string | null): object {
  return {
    name,
    kind: 'checkpoint',
    run_id: runId,
    step,
    domain: null,
    domain_state: 'absent',
    parent: { target: null, state: 'root' },
    merged: null,
    merged_verification: null,
    test: null,
    manifest_sha256: '0'.repeat(64),
    path: `/data/${runId}`,
    run_indexed: true,
    fold_id: mark === null ? null : runId,
    fold_equivalence: mark,
  };
}

let foldMark = 'unproven';

beforeEach(() => {
  foldMark = 'unproven';
  vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
    const url = new URL(String(input), 'http://local');
    const respond = (body: unknown): Promise<Response> =>
      Promise.resolve(
        new Response(JSON.stringify(body), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
    if (url.pathname === '/api/v1/tree') {
      return respond({
        nodes: [
          node(FOLD, 'fold_aaaaaaaaaaaa', 0, foldMark),
          node(CONTROL, 'fold_cccccccccccc', 0, 'control'),
          node(PLAIN, 'base-run', 5, null),
        ],
        edges: [],
        page: { limit: 2000, offset: 0, total: 3 },
        index_stale: [],
      });
    }
    if (url.pathname === '/api/v1/runs/fold_aaaaaaaaaaaa/checkpoints/0') {
      return respond({
        run_id: 'fold_aaaaaaaaaaaa',
        step: 0,
        manifest: { kind: 'checkpoint', name: FOLD },
        manifest_sha256: '0'.repeat(64),
        provider_sources: {},
        fold_equivalence: foldMark,
      });
    }
    return Promise.resolve(new Response('{}', { status: 404 }));
  });
});

afterEach(() => vi.unstubAllGlobals());

async function settle(): Promise<void> {
  for (let index = 0; index < 6; index += 1) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }
}

describe('[FoldMark] on the tree screen', () => {
  it.each(['unproven', 'failed'])(
    'should mark a %s fold, its control, and not a plain node',
    async (mark) => {
      foldMark = mark;
      render(
        <NavigationProvider initialScreen="checkpoints" initialParams={{}}>
          <CheckpointTreePage />
        </NavigationProvider>,
      );
      await settle();
      const fold = within(screen.getByTestId(`tree-node-${FOLD}`)).getByTestId('fold-mark');
      expect(fold).toHaveAttribute('data-fold-equivalence', mark);
      expect(fold).toHaveTextContent(mark === 'failed' ? 'Fold failed' : 'Fold unproven');
      expect(fold).toHaveTextContent('cannot be a run’s base');
      expect(
        within(screen.getByTestId(`tree-node-${CONTROL}`)).getByTestId('fold-mark'),
      ).toHaveTextContent('Folded control');
      expect(
        within(screen.getByTestId(`tree-node-${PLAIN}`)).queryByTestId('fold-mark'),
      ).toBeNull();

      // The opened manifest carries the same mark, from the checkpoint answer.
      fireEvent.click(screen.getByTestId(`manifest-toggle-${FOLD}`));
      await settle();
      expect(within(screen.getByTestId('tree-manifest')).getByTestId('fold-mark')).toHaveAttribute(
        'data-fold-equivalence',
        mark,
      );
    },
  );
});

describe('[FoldMark] on the checkpoint screen', () => {
  it.each(['unproven', 'failed', 'proven'])(
    'should show the %s mark the answer carries',
    async (mark) => {
      foldMark = mark;
      render(<CheckpointManifestPanel runId="fold_aaaaaaaaaaaa" step={0} />);
      await settle();
      const shown = within(screen.getByTestId('manifest-view')).getByTestId('fold-mark');
      expect(shown).toHaveAttribute('data-fold-equivalence', mark);
    },
  );
});

describe('[FoldMark] values', () => {
  it('should mark nothing for a non-fold or an unknown value, never read it as a pass', () => {
    const { container } = render(
      <>
        <FoldMark equivalence={null} />
        <FoldMark equivalence="weird" />
      </>,
    );
    expect(container).toBeEmptyDOMElement();
    expect(asFoldEquivalence('weird')).toBeNull();
    expect(asFoldEquivalence('failed')).toBe('failed');
  });
});
