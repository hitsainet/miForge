/**
 * The weights identity and the lens boundary on screen (feature 024, FR-024.14).
 *
 * The identity fixtures are miForge's own golden (`docs/schemas/examples/weights-identity/
 * expected-identity.json`), the bytes the backend serializer writes, so the screen is tested on
 * the identity the API actually serves. Three wiring tests mount the real screens: the
 * checkpoint tree (the mark on a node and the identity in an opened manifest), the run view of
 * an attached run, and its manifest panel; removing any of the four wiring lines turns one red
 * (controls in `0xcc/reviews/024_build_record.md`).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { App } from '@/App';
import { ThemeProvider } from '@/contexts/ThemeContext';
import { NavigationProvider } from '@/contexts/NavigationContext';
import { useRunStore } from '@/stores/runStore';
import { asStaleLensReason, asWeightsIdentity, STALE_LENS_REASONS } from '@/api/jlens';
import { toTreeResponse } from '@/api/tree';
import { CheckpointTreePage } from '@/components/panels/tree/CheckpointTreePage';
import { CheckpointManifestPanel } from '@/components/panels/run/ManifestView';
import { IDENTITY_HELP, WeightsIdentityRow } from './WeightsIdentityRow';
import { STALE_LENS_LABELS, StaleLensMark } from './StaleLensMark';

const GOLDEN = JSON.parse(
  readFileSync(
    path.resolve(
      __dirname,
      '../../../../docs/schemas/examples/weights-identity/expected-identity.json',
    ),
    'utf-8',
  ),
) as { checkpoint: Record<string, unknown>; adapter: Record<string, unknown> };

const ATTACHED = {
  repo_id: 'org/served-model',
  revision: null,
  quantization: null,
  dtype: null,
  origin: 'miserver_resident',
  weights_sha256: null,
  base: { repo_id: 'org/served-model', revision: null, manifest_sha256: 'a'.repeat(64) },
  commits_since_load: 3,
  unrecorded: {
    revision: 'revision_unrecorded',
    quantization: 'quantization_unrecorded',
    dtype: 'dtype_unrecorded',
    weights_sha256: 'counted_not_hashed',
  },
};

async function settle(): Promise<void> {
  for (let index = 0; index < 6; index += 1) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }
}

const respond = (body: unknown): Response =>
  new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('[WeightsIdentityRow]', () => {
  it('should show a checkpoint identity field by field, with each null as its reason', () => {
    render(<WeightsIdentityRow identity={asWeightsIdentity(GOLDEN.checkpoint)} />);
    const row = screen.getByTestId('weights-identity');
    expect(screen.getByTestId('weights-identity-origin')).toHaveTextContent('a miForge checkpoint');
    expect(row).toHaveTextContent(String(GOLDEN.checkpoint['repo_id']));
    expect(row).toHaveTextContent(String(GOLDEN.checkpoint['weights_sha256']).slice(0, 12));
    expect(row).toHaveTextContent('bfloat16');
    expect(row).toHaveTextContent('none (written unquantized)');
    expect(row.querySelector('[data-unrecorded="revision_unrecorded"]')).toHaveTextContent(
      'not recorded',
    );
    expect(screen.getByTestId('weights-identity-help')).toHaveTextContent(IDENTITY_HELP);
    expect(row).toHaveTextContent('never clears or refreshes a lens');
  });

  it('should show an adapter on a Hub base with the base revision not recorded', () => {
    render(<WeightsIdentityRow identity={asWeightsIdentity(GOLDEN.adapter)} />);
    expect(screen.getByTestId('weights-identity-origin')).toHaveTextContent('a miForge adapter');
    expect(screen.getByTestId('weights-identity-base-revision')).toHaveTextContent(
      'revision not recorded',
    );
  });

  it('should show an attached run as counted, not hashed', () => {
    render(<WeightsIdentityRow identity={asWeightsIdentity(ATTACHED)} />);
    expect(screen.getByTestId('weights-identity-commits')).toHaveTextContent(
      '3(counted, not hashed)',
    );
    expect(
      screen
        .getByTestId('weights-identity')
        .querySelector('[data-unrecorded="counted_not_hashed"]'),
    ).toHaveTextContent('counted, not hashed');
  });

  it('should render nothing for no identity, and never fill one in', () => {
    const { container } = render(<WeightsIdentityRow identity={asWeightsIdentity(null)} />);
    expect(container).toBeEmptyDOMElement();
    expect(asWeightsIdentity({ origin: 'checkpoint' })).toBeNull();
  });
});

describe('[StaleLensMark]', () => {
  it.each(
    STALE_LENS_REASONS.filter((r) => r !== 'identical' && r !== 'not_compared').map((r) => [r]),
  )('should label %s in words', (reason) => {
    render(<StaleLensMark boundary={true} reason={reason} sentence="Trained from its parent." />);
    const mark = screen.getByTestId('stale-lens-mark');
    expect(mark).toHaveTextContent(`Lens boundary: ${STALE_LENS_LABELS[reason]}`);
    expect(mark).toHaveTextContent('Trained from its parent.');
  });

  it('should say not compared, which is never a pass', () => {
    render(<StaleLensMark boundary={null} reason="not_compared" sentence={null} />);
    expect(screen.getByTestId('stale-lens-mark')).toHaveTextContent('Lens boundary: not compared');
  });

  it('should carry no mark for an identical re-save or an unmarked node', () => {
    const { container } = render(
      <>
        <StaleLensMark boundary={false} reason="identical" sentence="Same weights." />
        <StaleLensMark boundary={undefined} reason={undefined} />
      </>,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it('should let the boolean decide: false is no mark whatever the reason', () => {
    const { container } = render(
      <StaleLensMark boundary={false} reason="trained" sentence="Trained from its parent." />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it('should read an absent or unknown reason as not compared', () => {
    expect(asStaleLensReason(undefined)).toBe('not_compared');
    expect(asStaleLensReason('fresh')).toBe('not_compared');
  });
});

describe('[tree] the boundary fields are parsed', () => {
  it('should carry the boundary, reason, sentence and weights hash of each node', () => {
    const parsed = toTreeResponse({
      nodes: [
        {
          name: 'n',
          kind: 'checkpoint',
          run_id: 'r',
          step: 2,
          domain: null,
          domain_state: 'asserted_null',
          parent: { target: 'p', state: 'ok' },
          merged: null,
          merged_verification: null,
          run_indexed: true,
          test: null,
          manifest_sha256: null,
          path: '/x',
          weights_sha256: 'b'.repeat(64),
          stale_lens_boundary: true,
          stale_lens_reason: 'trained',
          stale_lens_sentence: 'Trained from p.',
        },
      ],
    });
    expect(parsed.ok).toBe(true);
    const node = parsed.ok ? parsed.value.nodes[0]! : null;
    expect(node?.stale_lens_boundary).toBe(true);
    expect(node?.stale_lens_reason).toBe('trained');
    expect(node?.stale_lens_sentence).toBe('Trained from p.');
    expect(node?.weights_sha256).toBe('b'.repeat(64));
  });
});

describe('[CheckpointTreePage] the mark and the identity are wired', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://local').pathname;
      const node = (step: number, boundary: boolean | null, reason: string) => ({
        name: `run-a/step-${step}`,
        kind: 'checkpoint',
        run_id: 'run-a',
        step,
        domain: 'notary',
        domain_state: 'recorded',
        parent:
          step === 10
            ? { target: null, state: 'root' }
            : { target: `run-a/step-${step - 10}`, state: 'ok' },
        merged: null,
        merged_verification: null,
        test: null,
        manifest_sha256: String(step).padStart(64, '0'),
        path: `/data/run-a/step-${step}`,
        run_indexed: true,
        stale_lens_boundary: boundary,
        stale_lens_reason: reason,
        stale_lens_sentence: `sentence for ${step}`,
      });
      if (url === '/api/v1/tree') {
        return Promise.resolve(
          respond({
            nodes: [node(10, true, 'trained_from_base'), node(20, false, 'identical')],
            page: { limit: 2000, offset: 0, total: 2 },
            index_stale: [],
          }),
        );
      }
      if (url === '/api/v1/runs/run-a/checkpoints/20') {
        return Promise.resolve(
          respond({
            run_id: 'run-a',
            step: 20,
            manifest: { kind: 'checkpoint' },
            manifest_sha256: '2'.repeat(64),
            weights_identity: GOLDEN.checkpoint,
          }),
        );
      }
      return Promise.resolve(new Response('{}', { status: 404 }));
    });
  });

  it('should mark the trained root and not the identical re-save', async () => {
    render(
      <NavigationProvider initialScreen="checkpoints">
        <CheckpointTreePage />
      </NavigationProvider>,
    );
    await settle();
    const root = screen.getByTestId('tree-row-run-a/step-10');
    expect(within(root).getByTestId('stale-lens-mark')).toHaveTextContent(
      'Lens boundary: trained from the base model',
    );
    expect(
      within(screen.getByTestId('tree-row-run-a/step-20')).queryByTestId('stale-lens-mark'),
    ).toBeNull();
  });

  it("should show the opened manifest's weights identity", async () => {
    render(
      <NavigationProvider initialScreen="checkpoints">
        <CheckpointTreePage />
      </NavigationProvider>,
    );
    await settle();
    fireEvent.click(screen.getByTestId('manifest-toggle-run-a/step-20'));
    await settle();
    const panel = screen.getByTestId('tree-manifest');
    expect(within(panel).getByTestId('weights-identity-origin')).toHaveTextContent(
      'a miForge checkpoint',
    );
    expect(within(panel).getByTestId('help-link-jlens')).toBeInTheDocument();
  });
});

describe('[CheckpointManifestPanel] the identity is wired', () => {
  it("should show the checkpoint answer's weights identity", async () => {
    vi.stubGlobal('fetch', () =>
      Promise.resolve(
        respond({
          run_id: 'run-a',
          step: 40,
          manifest: { kind: 'checkpoint' },
          manifest_sha256: '4'.repeat(64),
          provider_sources: {},
          weights_identity: GOLDEN.checkpoint,
        }),
      ),
    );
    render(<CheckpointManifestPanel runId="run-a" step={40} />);
    await settle();
    expect(screen.getByTestId('weights-identity-origin')).toHaveTextContent('a miForge checkpoint');
  });
});

describe('[RunViewPage] an attached run shows its identity', () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
      const url = String(input);
      let body: unknown = {};
      if (/\/checkpoints/.test(url)) {
        body = { run_id: 'run-a', checkpoints: [], latest_step: null, steps_on_disk: [] };
      } else if (/\/scores/.test(url)) {
        body = {
          run_id: 'run-a',
          scores: [],
          test_every: 10,
          retention_every: 10,
          exposure_window_steps: 10,
          provider_discontinuities: [],
        };
      } else if (/\/batches/.test(url)) {
        body = { run_id: 'run-a', batches: [], count: 0, limit: 50, next_before: null };
      } else if (/\/api\/v1\/runs\/run-a\/steps/.test(url)) {
        body = { run_id: 'run-a', steps: [], count: 0, limit: 200, next_before_step: null };
      } else if (/\/api\/v1\/runs\/run-a(\?|$)/.test(url)) {
        body = {
          run_id: 'run-a',
          status: 'running',
          run_type: 'change',
          last_step: 2,
          cancel_requested_at: null,
          failure_code: null,
          heartbeat: {
            heartbeat_at: null,
            age_seconds: null,
            longest_gap_seconds: null,
            lapse_threshold_seconds: 300,
            lapsed: false,
          },
          attachment: null,
          acquisition_mode: 'attach',
          archived_at: null,
          weights_identity: ATTACHED,
        };
      }
      return Promise.resolve(respond(body));
    });
  });

  afterEach(() => {
    act(() => useRunStore.getState().open(''));
    window.localStorage.clear();
  });

  it('should show the resident model, its count and the help link', async () => {
    render(
      <ThemeProvider initialTheme="dark">
        <App initialScreen="run" initialParams={{ runId: 'run-a' }} />
      </ThemeProvider>,
    );
    const row = await screen.findByTestId('weights-identity');
    expect(within(row).getByTestId('weights-identity-origin')).toHaveTextContent(
      "miServer's resident model",
    );
    expect(within(row).getByTestId('weights-identity-commits')).toHaveTextContent('3');
    expect(within(row).getByTestId('help-link-jlens')).toBeInTheDocument();
  });
});

describe('[StaleLensMark] tokenizer leg (ENH-018 028, FR-028.25)', () => {
  it('should know tokenizer_changed as a reason and name it, never reading it as not compared', () => {
    expect(STALE_LENS_REASONS).toContain('tokenizer_changed');
    expect(asStaleLensReason('tokenizer_changed')).toBe('tokenizer_changed');
    render(
      <StaleLensMark
        boundary={true}
        reason="tokenizer_changed"
        sentence="The tokenizer differs."
      />,
    );
    expect(screen.getByText(/Lens boundary: tokenizer changed/)).toBeInTheDocument();
  });
});
