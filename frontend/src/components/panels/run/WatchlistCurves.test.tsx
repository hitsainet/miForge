import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { ApiResult } from '@/api/client';
import type { RunWatchlistScores, WatchlistScorePoint } from '@/api/watchlist';
import { dotFor, WatchlistCurves, watchlistRows } from './WatchlistCurves';

const point = (step: number, fresh: boolean, adhoc = false): WatchlistScorePoint => ({
  step,
  score: step / 10,
  n: 8,
  lens_fresh: fresh,
  lens_check: fresh ? 'match' : 'stale',
  out_of_cadence: adhoc,
  freshness_sentence: fresh ? null : 'read through the lens of org/model@main',
});

const ANSWER: RunWatchlistScores = {
  run_id: 'run-1',
  pin: {
    watchlist: 'watch',
    handoff_id: 'h-1',
    definition_id: 'jlens.concept_minus_mean_control_logit/1',
    aggregation: 'mean',
    layers: [0],
    lens_slug: 'l-1',
    watchlist_sha256: 'd'.repeat(64),
    lens_sha256: 'e'.repeat(64),
  },
  refused: null,
  concepts: [
    {
      concept_index: 0,
      concept: ' Paris',
      scale: 'lens logit difference',
      points: [point(0, true), point(2, false), point(3, false, true)],
    },
  ],
  legend: 'read through the lens of the starting weights',
};

const loader = (value: RunWatchlistScores) => (): Promise<ApiResult<RunWatchlistScores>> =>
  Promise.resolve({ ok: true, value });

describe('WatchlistCurves', () => {
  it('reads the route for its run and shows the stale-lens sentence', async () => {
    const asked: string[] = [];
    const load = (runId: string) => {
      asked.push(runId);
      return loader(ANSWER)();
    };
    render(<WatchlistCurves runId="run-1" load={load} />);
    expect(await screen.findByTestId('watchlist-legend')).toHaveTextContent(ANSWER.legend);
    expect(asked).toEqual(['run-1']);
  });

  it('shows the recorded refusal by code', async () => {
    render(
      <WatchlistCurves
        runId="run-1"
        load={loader({
          ...ANSWER,
          pin: null,
          refused: { code: 'watchlist_lens_mismatch', message: 'No.' },
        })}
      />,
    );
    expect(await screen.findByTestId('watchlist-refused')).toHaveTextContent(
      'watchlist_lens_mismatch',
    );
  });

  it('says when the run has no watchlist', async () => {
    render(<WatchlistCurves runId="run-1" load={loader({ ...ANSWER, pin: null, concepts: [] })} />);
    expect(await screen.findByTestId('watchlist-none')).toBeInTheDocument();
  });

  it('builds one row per step with every concept in it', () => {
    const rows = watchlistRows(ANSWER);
    expect(rows.map((row) => row['step'])).toEqual([0, 2, 3]);
    expect(rows[1]!['c0']).toBe(0.2);
  });

  it('draws a stale point hollow, a fresh one filled, an ad-hoc one square', () => {
    const Dot = dotFor(0, 'red');
    const rows = watchlistRows(ANSWER);
    const { container } = render(
      <svg>
        {rows.map((row) => (
          <Dot key={String(row['step'])} cx={1} cy={1} payload={row} />
        ))}
      </svg>,
    );
    const fresh = container.querySelector('[data-testid="watchlist-dot-0-0"]')!;
    const stale = container.querySelector('[data-testid="watchlist-dot-0-2"]')!;
    const adhoc = container.querySelector('[data-testid="watchlist-dot-0-3"]')!;
    expect(fresh.getAttribute('fill')).toBe('red');
    expect(stale.getAttribute('fill')).toBe('none');
    expect(adhoc.tagName.toLowerCase()).toBe('rect');
    expect(adhoc.getAttribute('data-state')).toBe('stale-adhoc');
  });
});
