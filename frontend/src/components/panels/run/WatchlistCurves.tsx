/**
 * The run's watchlist scores, one line per concept (feature 027, FR-027.5, FR-027.6, FR-027.9).
 *
 * - A point read through a lens that does not describe these weights (`lens_fresh: false`) is
 *   drawn **hollow**, and the legend says why in the route's own sentence. Every point after
 *   the first optimizer step is hollow: the lens was fitted on the starting weights.
 * - An ad-hoc point (Evaluate now, `out_of_cadence`) is drawn as a square: it is charted, and
 *   no stop condition reads it.
 * - The scale is a lens-logit difference, unbounded, so this is its own chart and never the
 *   0-to-1 test and retention chart.
 * - A run with no watchlist says so; a run whose watchlist could not be pinned shows the
 *   refusal it recorded, by code.
 * - A run whose definition has a `watchlist_limit` draws its bound as a dashed line, labelled
 *   with the concept and the direction that stops the run (2026-12-24, defect 5).
 */
import { useEffect, useState, type ReactNode } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ApiFailure } from '@/api/errors';
import {
  fetchWatchlistScores,
  type RunWatchlistScores,
  type WatchlistLimitBound,
  type WatchlistScorePoint,
} from '@/api/watchlist';
import { Card } from '@/components/common/Card';
import { FailureNotice } from '@/components/common/FailureNotice';
import { MonoId } from '@/components/common/MonoId';

/** Concept strokes, in order. Not the accent: ADR-012 keeps it for the loss curve. */
const STROKES: readonly string[] = [
  'var(--mf-text)',
  'var(--mf-amber)',
  'var(--mf-cyan)',
  'var(--mf-green)',
];

export interface WatchlistCurvesProps {
  readonly runId: string;
  /** The loader; a test passes its own. */
  readonly load?: typeof fetchWatchlistScores;
}

type State =
  | { readonly kind: 'loading' }
  | { readonly kind: 'failed'; readonly failure: ApiFailure }
  | { readonly kind: 'ready'; readonly value: RunWatchlistScores };

/** One row per step, a column per concept, and the point itself for the dot renderer. */
export function watchlistRows(
  value: RunWatchlistScores,
): readonly Record<string, number | WatchlistScorePoint | null>[] {
  const byStep = new Map<number, Record<string, number | WatchlistScorePoint | null>>();
  for (const series of value.concepts) {
    for (const point of series.points) {
      const row = byStep.get(point.step) ?? { step: point.step };
      row[`c${series.concept_index}`] = point.score;
      row[`p${series.concept_index}`] = point;
      byStep.set(point.step, row);
    }
  }
  return [...byStep.values()].sort((a, b) => Number(a['step']) - Number(b['step']));
}

interface DotProps {
  readonly cx?: number;
  readonly cy?: number;
  readonly payload?: Record<string, unknown>;
}

export function dotFor(conceptIndex: number, stroke: string) {
  return function WatchlistDot({ cx, cy, payload }: DotProps): ReactNode {
    const point = payload?.[`p${conceptIndex}`] as WatchlistScorePoint | undefined;
    if (cx === undefined || cy === undefined || point === undefined) return null;
    const fill = point.lens_fresh ? stroke : 'none';
    const state = `${point.lens_fresh ? 'fresh' : 'stale'}${point.out_of_cadence ? '-adhoc' : ''}`;
    return point.out_of_cadence ? (
      <rect
        x={cx - 4}
        y={cy - 4}
        width={8}
        height={8}
        stroke={stroke}
        fill={fill}
        data-testid={`watchlist-dot-${conceptIndex}-${point.step}`}
        data-state={state}
      />
    ) : (
      <circle
        cx={cx}
        cy={cy}
        r={4}
        stroke={stroke}
        fill={fill}
        data-testid={`watchlist-dot-${conceptIndex}-${point.step}`}
        data-state={state}
      />
    );
  };
}

/** The bound line's props: at the limit, red dashed, labelled with concept and direction. */
export function limitLine(limit: WatchlistLimitBound) {
  return {
    y: limit.bound,
    stroke: 'var(--mf-red)',
    strokeDasharray: '6 3',
    ifOverflow: 'extendDomain' as const,
    label: {
      value: `limit: ${limit.concept.trim() || limit.concept} ${limit.direction} ${limit.bound}`,
      fill: 'var(--mf-red)',
      fontSize: 12,
      position:
        limit.direction === 'below' ? ('insideBottomRight' as const) : ('insideTopRight' as const),
    },
  };
}

export function WatchlistCurves({
  runId,
  load = fetchWatchlistScores,
}: WatchlistCurvesProps): ReactNode {
  const [state, setState] = useState<State>({ kind: 'loading' });
  useEffect(() => {
    let live = true;
    void load(runId).then((result) => {
      if (!live) return;
      setState(
        result.ok
          ? { kind: 'ready', value: result.value }
          : { kind: 'failed', failure: result.failure },
      );
    });
    return () => {
      live = false;
    };
  }, [runId, load]);

  if (state.kind === 'loading') return null;
  if (state.kind === 'failed') {
    return <FailureNotice failure={state.failure} surface="the watchlist scores" />;
  }
  // A backend from before 027 answers this path with no such fields: read as no watchlist.
  const value: RunWatchlistScores = {
    ...state.value,
    pin: state.value.pin ?? null,
    refused: state.value.refused ?? null,
    concepts: state.value.concepts ?? [],
    legend: state.value.legend ?? '',
  };
  if (value.pin === null && value.refused === null) {
    return (
      <Card data-testid="watchlist-none">
        <div className="text-heading">Watchlist scores</div>
        <div className="text-hint text-dim">
          This run has no watchlist. Add a watchlist block to a run definition to score one.
        </div>
      </Card>
    );
  }
  if (value.refused !== null) {
    return (
      <Card data-testid="watchlist-refused">
        <div className="text-heading">Watchlist scores</div>
        <div className="text-hint">
          No watchlist was scored: <MonoId value={value.refused.code} />. {value.refused.message}
        </div>
      </Card>
    );
  }
  const rows = watchlistRows(value);
  const limit = value.limit ?? null;
  const limitText =
    limit === null
      ? null
      : `stop when ${limit.concept.trim() || limit.concept} is ${limit.direction} ${limit.bound}` +
        (limit.consecutive_boundaries === null
          ? ''
          : ` for ${limit.consecutive_boundaries} boundar${limit.consecutive_boundaries === 1 ? 'y' : 'ies'} in a row`);
  const scale = value.concepts[0]?.scale ?? '';
  const anyStale = value.concepts.some((series) =>
    series.points.some((point) => !point.lens_fresh),
  );
  return (
    <Card data-testid="watchlist-curves">
      <div className="text-heading">Watchlist scores</div>
      <div className="mb-2 text-hint text-dim">
        Watchlist <MonoId value={value.pin?.watchlist ?? ''} />, lens{' '}
        <MonoId value={value.pin?.lens_slug ?? ''} />. Scale: {scale}. A square is an ad-hoc score
        no stop condition reads.
      </div>
      {limitText === null ? null : (
        <div className="mb-2 text-hint text-red" data-testid="watchlist-limit">
          Limit: {limitText}.
        </div>
      )}
      {anyStale ? (
        <div className="mb-2 text-hint" data-testid="watchlist-legend">
          Hollow points: {value.legend}
        </div>
      ) : null}
      {rows.length === 0 ? (
        <div className="text-hint text-dim" data-testid="watchlist-empty">
          No boundary has been scored yet.
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={[...rows]} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
            <CartesianGrid stroke="var(--mf-line)" strokeDasharray="3 3" />
            <XAxis dataKey="step" stroke="var(--mf-dim)" tick={{ fontSize: 12 }} />
            <YAxis stroke="var(--mf-dim)" tick={{ fontSize: 12 }} />
            <Tooltip
              contentStyle={{
                background: 'var(--mf-card)',
                border: '1px solid var(--mf-line)',
                borderRadius: 'var(--radius-control)',
              }}
            />
            <Legend />
            {limit === null ? null : <ReferenceLine {...limitLine(limit)} />}
            {value.concepts.map((series, at) => {
              const stroke = STROKES[at % STROKES.length]!;
              return (
                <Line
                  key={series.concept_index}
                  type="monotone"
                  dataKey={`c${series.concept_index}`}
                  name={series.concept}
                  stroke={stroke}
                  connectNulls={false}
                  isAnimationActive={false}
                  dot={dotFor(series.concept_index, stroke)}
                />
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      )}
    </Card>
  );
}
