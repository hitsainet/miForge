/**
 * Defects 3 and 5 (2026-12-24): what the charts are asked to draw. Recharts renders nothing
 * measurable in jsdom, so its parts are stand-ins that render a reference line's position and
 * label as text. Removing `<SavePointMarks ... kind="adapter" />` from `RunCurves`, or the limit's
 * `ReferenceLine` from `WatchlistCurves`, turns this file red.
 */
import type { ReactNode } from 'react';
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';

// A stand-in for each chart part: containers pass their children through, and a reference line
// renders its position and label as text, so the test reads what the chart was asked to draw.
vi.mock('recharts', () => {
  const Pass = ({ children }: { children?: ReactNode }) => <div>{children}</div>;
  const Nothing = () => null;
  return {
    ResponsiveContainer: Pass,
    LineChart: Pass,
    CartesianGrid: Nothing,
    Legend: Nothing,
    Line: Nothing,
    Tooltip: Nothing,
    XAxis: Nothing,
    YAxis: Nothing,
    ReferenceLine: (props: {
      x?: number;
      y?: number;
      strokeDasharray?: string;
      label?: { value?: string };
    }) => (
      <span data-testid="reference-line" data-x={props.x} data-y={props.y}>
        {props.label?.value ?? ''}
      </span>
    ),
  };
});

import { RunCurves } from './RunCurves';
import { WatchlistCurves } from './WatchlistCurves';
import type { RunWatchlistScores } from '@/api/watchlist';
import type { StepRecord } from '@/types/run';

const steps: readonly StepRecord[] = [10, 20, 30].map((step) => ({
  step,
  loss: 2 - step / 100,
  grad_norm: null,
  learning_rate: null,
  wall_time_ms: null,
  batch_source_hashes: null,
}));

describe('adapter save points on the loss chart (defect 3)', () => {
  it('marks each adapter save, labelled, and names how many', () => {
    render(
      <RunCurves
        steps={steps}
        scores={[]}
        savePoints={[]}
        adapterPoints={[10, 20]}
        providerDiscontinuities={[]}
        floor={null}
      />,
    );
    expect(screen.getByTestId('curve-adapter-saves')).toHaveTextContent('2 adapter save points');
    expect(screen.queryByTestId('curve-no-saves')).toBeNull();
    const lines = screen.getAllByTestId('reference-line');
    expect(lines.map((line) => [line.dataset['x'], line.textContent])).toEqual([
      ['10', 'adapter'],
      ['20', 'adapter'],
    ]);
  });
});

const point = (step: number, score: number) => ({
  step,
  score,
  n: 8,
  lens_fresh: true,
  lens_check: 'match',
  out_of_cadence: false,
  freshness_sentence: null,
});

const ANSWER: RunWatchlistScores = {
  run_id: 'run-1',
  pin: {
    watchlist: 'watch',
    handoff_id: 'h-1',
    definition_id: 'd/1',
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
      points: [point(1, 0.2), point(2, 0.9)],
    },
  ],
  legend: '',
  limit: {
    concept: ' Paris',
    concept_index: 0,
    bound: 1.5,
    direction: 'above',
    consecutive_boundaries: 2,
  },
};

describe('the watchlist_limit bound (defect 5)', () => {
  it('draws the bound with its concept and direction, and says it in words', async () => {
    render(
      <WatchlistCurves runId="run-1" load={() => Promise.resolve({ ok: true, value: ANSWER })} />,
    );
    expect(await screen.findByTestId('watchlist-limit')).toHaveTextContent(
      'stop when Paris is above 1.5 for 2 boundaries in a row',
    );
    const lines = screen.getAllByTestId('reference-line');
    expect(lines.map((line) => [line.dataset['y'], line.textContent])).toEqual([
      ['1.5', 'limit: Paris above 1.5'],
    ]);
  });

  it('draws no bound for a run without a limit', async () => {
    render(
      <WatchlistCurves
        runId="run-1"
        load={() => Promise.resolve({ ok: true, value: { ...ANSWER, limit: null } })}
      />,
    );
    await screen.findByTestId('watchlist-curves');
    expect(screen.queryByTestId('watchlist-limit')).toBeNull();
    expect(screen.queryAllByTestId('reference-line')).toHaveLength(0);
  });
});
