/**
 * What an attach will make stale (feature 024, FR-024.9, .14; PD-024-1).
 *
 * Above the primary button on the attach screens (New run in attach mode, a continue's submit),
 * read from `GET /api/v1/jlens/impact` on mount and on "Refresh"; and on an attach approval, from
 * the summary the agent filed (`summary.jlens_impact`), with no fetch. It lists miServer's armed
 * watchlists and active J-Lens profiles: their lenses will be marked stale in miServer when the
 * first changed weight is served. miForge marks nothing itself and never says a lens is fresh.
 */
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { Microscope } from 'lucide-react';
import type { ApiResult } from '@/api/client';
import { asJlensImpact, fetchJlensImpact, type JlensImpact } from '@/api/jlens';
import { describeFailure } from '@/api/errors';
import { Button } from '@/components/common/Button';
import { MonoId } from '@/components/common/MonoId';
import { LocalTimeText } from '@/components/common/LocalTime';
import { HelpLink } from '@/components/help/HelpLink';

export const IMPACT_HELP =
  'Attaching trains the weights miServer is serving. Every lens fitted on those weights is then ' +
  'out of date, so miServer marks the watchlists and profiles that use one as stale once the ' +
  'first changed weight is served. Nothing is cleared: reload the original weights in miServer ' +
  'to make them current again.';

function Lens({ slug, sha }: { slug: string | null; sha: string | null }): ReactNode {
  return (
    <>
      {slug ?? 'lens not named'}
      {sha === null ? null : (
        <>
          {' '}
          <MonoId value={sha} />
        </>
      )}
    </>
  );
}

/** One impact block, as the server answered it. */
export function JlensImpactView({
  impact,
  testId = 'jlens-impact',
}: {
  readonly impact: JlensImpact;
  readonly testId?: string | undefined;
}): ReactNode {
  const watchlists = impact.watchlists ?? [];
  const profiles = impact.profiles ?? [];
  const none = impact.state === 'known' && watchlists.length === 0 && profiles.length === 0;
  return (
    <div data-testid={testId} data-state={impact.state}>
      <p className={impact.state === 'unknown' ? 'text-amber' : undefined}>
        {impact.state === 'unknown' ? (
          <span data-testid={`${testId}-unknown`}>{impact.sentence}</span>
        ) : none ? (
          <span data-testid={`${testId}-none`}>
            No watchlist is armed and no J-Lens profile is active in miServer, so no lens result
            there goes stale.
          </span>
        ) : (
          impact.sentence
        )}
      </p>
      {watchlists.length === 0 ? null : (
        <div className="mt-1">
          <div className="text-dim">Armed watchlists</div>
          <ul className="list-disc pl-5" data-testid={`${testId}-watchlists`}>
            {watchlists.map((row, index) => (
              <li key={row.id ?? index}>
                {row.name ?? row.id ?? 'unnamed'}: lens{' '}
                <Lens slug={row.lens_slug} sha={row.lens_sha256} />
              </li>
            ))}
          </ul>
        </div>
      )}
      {profiles.length === 0 ? null : (
        <div className="mt-1">
          <div className="text-dim">Active J-Lens profiles</div>
          <ul className="list-disc pl-5" data-testid={`${testId}-profiles`}>
            {profiles.map((row, index) => (
              <li key={row.id ?? index}>
                {row.name ?? row.id ?? 'unnamed'} ({row.primitive ?? 'primitive not named'}): lens{' '}
                <Lens slug={row.lens_slug} sha={row.lens_sha256} />
              </li>
            ))}
          </ul>
        </div>
      )}
      {impact.observed_at === null ? null : (
        <div className="mt-1 text-hint text-dim">
          <LocalTimeText iso={impact.observed_at} prefix="read from miServer " />
        </div>
      )}
    </div>
  );
}

/** The block from an approval's stored summary; nothing when the summary carries none. */
export function JlensImpactFromSummary({
  summary,
  testId,
}: {
  readonly summary: Readonly<Record<string, unknown>>;
  readonly testId?: string | undefined;
}): ReactNode {
  const impact = asJlensImpact(summary['jlens_impact']);
  if (impact === null) return null;
  return (
    <section className="rounded-control border border-line p-2 text-body">
      <div className="mb-1 text-hint text-text">Lenses this attach makes stale</div>
      <JlensImpactView impact={impact} testId={testId ?? 'jlens-impact'} />
    </section>
  );
}

/** The attach screens' panel: reads the impact now and on "Refresh". */
export function JlensImpactPanel(): ReactNode {
  const [impact, setImpact] = useState<JlensImpact | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const apply = useCallback((result: ApiResult<JlensImpact | null>) => {
    if (result.ok) {
      setImpact(result.value);
      setFailure(result.value === null ? 'miForge answered without an impact block.' : null);
    } else {
      setImpact(null);
      setFailure(describeFailure(result.failure));
    }
  }, []);

  const refresh = async (): Promise<void> => {
    setBusy(true);
    apply(await fetchJlensImpact());
    setBusy(false);
  };

  useEffect(() => {
    let live = true;
    void fetchJlensImpact().then((result) => {
      if (live) apply(result);
    });
    return () => {
      live = false;
    };
  }, [apply]);

  return (
    <section
      className="mb-3 rounded-control border border-line p-2 text-body"
      data-testid="jlens-impact-panel"
    >
      <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex items-center gap-1.5 text-hint text-text">
          <Microscope className="h-3.5 w-3.5" aria-hidden="true" />
          Lenses this attach makes stale
        </div>
        <div className="flex items-center gap-2">
          <HelpLink topic="jlens-impact" />
          <Button onClick={() => void refresh()} disabled={busy} data-testid="jlens-impact-refresh">
            {busy ? 'Reading…' : 'Refresh'}
          </Button>
        </div>
      </div>
      <p className="mb-2 text-hint text-dim" data-testid="jlens-impact-help">
        {IMPACT_HELP}
      </p>
      {failure === null ? null : (
        <p className="text-amber" data-testid="jlens-impact-failure">
          miForge could not read what this attach makes stale: {failure} Staleness is still enforced
          in miServer and miWorkbench.
        </p>
      )}
      {impact === null ? null : <JlensImpactView impact={impact} />}
    </section>
  );
}
