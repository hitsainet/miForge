/**
 * What an attach makes stale, on screen (feature 024, FR-024.9, .14, .15).
 *
 * The panel reads `GET /api/v1/jlens/impact` once on mount and once per Refresh (asserted by path
 * and count); an attach approval renders the block the agent's request stored, with no fetch.
 * The screens' wiring (New run in attach mode, a continue's submit) is tested in their own suites.
 * Control M18 (024 build record): the panel's help text removed turns this file red.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { NavigationProvider } from '@/contexts/NavigationContext';
import { asJlensImpact, type JlensImpact } from '@/api/jlens';
import type { Approval } from '@/api/approvals';
import { ApprovalCard } from '@/components/approvals/ApprovalCard';
import { IMPACT_HELP, JlensImpactPanel, JlensImpactView } from './JlensImpactPanel';

const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);

/** The block as `services/jlens_impact.py` answers it (its known shape). */
const KNOWN = {
  state: 'known',
  reason: null,
  watchlists: [
    { id: 'wl-1', name: 'refusals', lens_slug: 'llama-a', lens_sha256: SHA_A },
    { id: 'wl-2', name: 'deception', lens_slug: 'llama-b', lens_sha256: SHA_B },
  ],
  profiles: [
    {
      id: 'pr-1',
      name: 'swap-honesty',
      primitive: 'coordinate_swap',
      lens_slug: 'llama-b',
      lens_sha256: SHA_B,
    },
  ],
  observed_at: '2026-12-09T21:00:00+00:00',
  sentence: 'These will be marked stale when the first changed weight is served.',
  next_steps: [],
};

const UNKNOWN = {
  state: 'unknown',
  reason: 'miserver_unreachable',
  watchlists: null,
  profiles: null,
  observed_at: '2026-12-09T21:00:00+00:00',
  sentence:
    "miForge could not read miServer's J-Lens state: miserver_unreachable. Staleness is still " +
    'enforced in miServer and miWorkbench.',
  next_steps: [],
};

let calls: string[] = [];
let answer: unknown = KNOWN;

beforeEach(() => {
  calls = [];
  answer = KNOWN;
  vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
    const url = new URL(String(input), 'http://local');
    calls.push(url.pathname);
    return Promise.resolve(
      new Response(JSON.stringify(answer), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function settle(): Promise<void> {
  for (let index = 0; index < 6; index += 1) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }
}

function parsed(value: unknown): JlensImpact {
  const impact = asJlensImpact(value);
  if (impact === null) throw new Error('not an impact block');
  return impact;
}

describe('[jlens impact] the block', () => {
  it('lists the armed watchlists and active profiles with their lenses', () => {
    render(<JlensImpactView impact={parsed(KNOWN)} />);
    const block = screen.getByTestId('jlens-impact');
    expect(block).toHaveTextContent(KNOWN.sentence);
    const watchlists = screen.getByTestId('jlens-impact-watchlists');
    expect(watchlists).toHaveTextContent('refusals: lens llama-a');
    expect(watchlists).toHaveTextContent('deception: lens llama-b');
    expect(screen.getByTestId('jlens-impact-profiles')).toHaveTextContent(
      'swap-honesty (coordinate_swap): lens llama-b',
    );
  });

  it("shows the server's unknown sentence, never an empty list", () => {
    render(<JlensImpactView impact={parsed(UNKNOWN)} />);
    expect(screen.getByTestId('jlens-impact-unknown')).toHaveTextContent(UNKNOWN.sentence);
    expect(screen.queryByTestId('jlens-impact-none')).toBeNull();
  });

  it('says plainly when nothing is armed', () => {
    render(<JlensImpactView impact={parsed({ ...KNOWN, watchlists: [], profiles: [] })} />);
    expect(screen.getByTestId('jlens-impact-none')).toHaveTextContent('No watchlist is armed');
  });

  it('reads a known block with a list missing as unknown', () => {
    expect(parsed({ ...KNOWN, profiles: undefined }).state).toBe('unknown');
    expect(asJlensImpact({ state: 'known' })).toBeNull();
  });
});

describe('[jlens impact] the attach panel', () => {
  it('reads the route once on mount, with its help text, and once per Refresh', async () => {
    render(
      <NavigationProvider>
        <JlensImpactPanel />
      </NavigationProvider>,
    );
    await settle();
    expect(calls).toEqual(['/api/v1/jlens/impact']);
    const panel = screen.getByTestId('jlens-impact-panel');
    expect(within(panel).getByTestId('jlens-impact-help')).toHaveTextContent(IMPACT_HELP);
    expect(within(panel).getByTestId('help-link-jlens-impact')).toBeInTheDocument();
    expect(within(panel).getByTestId('jlens-impact-watchlists')).toHaveTextContent('refusals');
    answer = UNKNOWN;
    fireEvent.click(screen.getByTestId('jlens-impact-refresh'));
    await settle();
    expect(calls).toEqual(['/api/v1/jlens/impact', '/api/v1/jlens/impact']);
    expect(screen.getByTestId('jlens-impact-unknown')).toHaveTextContent('miserver_unreachable');
  });
});

describe('[jlens impact] the approval card', () => {
  const fixture = JSON.parse(
    readFileSync(path.resolve(__dirname, '../../../e2e/fixtures/approvals.json'), 'utf-8'),
  ) as { approvals: Approval[] };
  const attach = fixture.approvals.find((row) => row.action === 'hotupdate_attach');

  it('renders the stored block, with no fetch', () => {
    if (attach === undefined) throw new Error('the fixture holds no attach approval');
    const approval = { ...attach, summary: { ...attach.summary, jlens_impact: KNOWN } };
    render(
      <NavigationProvider>
        <ApprovalCard approval={approval} />
      </NavigationProvider>,
    );
    const block = screen.getByTestId(`approval-jlens-impact-${approval.approval_id}`);
    expect(block).toHaveTextContent('refusals: lens llama-a');
    expect(block).toHaveTextContent('swap-honesty (coordinate_swap)');
    expect(calls).toEqual([]);
    // Shown as the block, not as raw JSON in the facts list.
    const facts = screen.getByTestId(`approval-summary-${approval.approval_id}`);
    expect(facts).not.toHaveTextContent('jlens_impact');
  });

  it("renders the fixture's own block: the gate's unknown answer with miServer unset", () => {
    if (attach === undefined) throw new Error('the fixture holds no attach approval');
    render(
      <NavigationProvider>
        <ApprovalCard approval={attach} />
      </NavigationProvider>,
    );
    expect(screen.getByTestId(`approval-jlens-impact-${attach.approval_id}`)).toHaveTextContent(
      "miForge could not read miServer's J-Lens state: miserver_not_configured.",
    );
  });

  it('renders nothing for a summary without the block', () => {
    if (attach === undefined) throw new Error('the fixture holds no attach approval');
    const summary = Object.fromEntries(
      Object.entries(attach.summary).filter(([key]) => key !== 'jlens_impact'),
    );
    const approval = { ...attach, summary };
    render(
      <NavigationProvider>
        <ApprovalCard approval={approval} />
      </NavigationProvider>,
    );
    expect(screen.queryByTestId(`approval-jlens-impact-${attach.approval_id}`)).toBeNull();
  });
});
