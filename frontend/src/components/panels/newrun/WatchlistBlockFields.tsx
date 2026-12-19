/**
 * The run definition's `watchlist` block (feature 027, FR-027.1, FR-027.8).
 *
 * Which exported watchlist and lens the run is scored against, the seeded sample of an imported
 * part it is scored on, and the cadence. Optional: empty, the block is omitted and the run has
 * no watchlist. A `watchlist_limit` stop condition needs it, and the validator says so by name
 * (`watchlist_block_missing`). The part is a picker over the part index; the hand-off, the lens
 * and the watchlist's name are exported by the activation source, which this form cannot list.
 */
import { useCallback, type ReactNode } from 'react';
import { fetchParts } from '@/api/packs';
import { Card } from '@/components/common/Card';
import { Field, Input } from '@/components/common/Field';
import { Picker } from '@/components/common/Picker';
import { useListing } from '@/hooks/useListing';
import { partOptions } from '@/components/panels/packs/OnboardSteps';

export interface WatchlistBlockFieldsProps {
  readonly handoffRoute: string;
  readonly lensRoute: string;
  readonly name: string;
  readonly partId: string;
  readonly split: string;
  readonly size: string;
  readonly seed: string;
  readonly cadence: string;
  readonly onChange: (patch: Readonly<Record<string, string>>) => void;
  readonly loadParts?: typeof fetchParts;
}

const EXPORTED =
  'Exported by the activation source; miForge reads it once when the run starts and cannot list its exports here.';

/** The two cadences the block takes (`WatchlistBlock.cadence`). */
const CADENCES = [
  { value: 'test', label: 'test', detail: 'Scored at every test boundary' },
  { value: 'retention', label: 'retention', detail: 'Scored at every retention boundary' },
] as const;

export function WatchlistBlockFields({
  handoffRoute,
  lensRoute,
  name,
  partId,
  split,
  size,
  seed,
  cadence,
  onChange,
  loadParts = fetchParts,
}: WatchlistBlockFieldsProps): ReactNode {
  const read = useCallback(() => loadParts({}), [loadParts]);
  const { listing } = useListing(read, partOptions);
  return (
    <Card className="mb-4" data-testid="watchlist-block">
      <div className="mb-1 text-heading">Watchlist</div>
      <div className="mb-2 text-hint text-dim">
        Optional. Scores the run&apos;s model on an exported J-Lens watchlist at each boundary, on a
        fixed seeded sample of a part. Leave every field empty for no watchlist. A watchlist_limit
        stop condition needs this block.
      </div>
      <div className="grid grid-cols-1 gap-x-4 sm:grid-cols-2">
        <Field label="Hand-off route" hint="The route of the exported hand-off document.">
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              value={handoffRoute}
              entry="id-fallback"
              entryReason={EXPORTED}
              onChange={(event) => onChange({ watchlistHandoffRoute: event.target.value })}
              data-testid="watchlist-handoff-route"
            />
          )}
        </Field>
        <Field label="Lens route" hint="The route of the lens file the hand-off names.">
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              value={lensRoute}
              entry="id-fallback"
              entryReason={EXPORTED}
              onChange={(event) => onChange({ watchlistLensRoute: event.target.value })}
              data-testid="watchlist-lens-route"
            />
          )}
        </Field>
        <Field label="Watchlist" hint="The watchlist's name in the hand-off.">
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              value={name}
              entry="id-fallback"
              entryReason={EXPORTED}
              onChange={(event) => onChange({ watchlistName: event.target.value })}
              data-testid="watchlist-name"
            />
          )}
        </Field>
        <Field label="Sample part" hint="The imported part the prompts are drawn from.">
          {({ id, describedBy }) => (
            <Picker
              id={id}
              describedBy={describedBy}
              value={partId}
              onChange={(value) => onChange({ watchlistPartId: value })}
              listing={listing}
              placeholder="Choose a part"
              empty="No part is indexed. Import one with Import part on Domain packs."
              surface="the part index"
              data-testid="watchlist-part"
            />
          )}
        </Field>
        <Field label="Split" hint="A split of the part. Empty draws from the whole part.">
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              value={split}
              entry="id-fallback"
              entryReason="The part's splits are named in its manifest, which this form does not read."
              onChange={(event) => onChange({ watchlistSplit: event.target.value })}
              data-testid="watchlist-split"
            />
          )}
        </Field>
        <Field label="Sample size" hint="How many prompts are scored at each boundary.">
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              inputMode="numeric"
              value={size}
              entry="number"
              onChange={(event) => onChange({ watchlistSize: event.target.value })}
              data-testid="watchlist-size"
            />
          )}
        </Field>
        <Field label="Sample seed" hint="The same seed draws the same prompts at every boundary.">
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              inputMode="numeric"
              value={seed}
              entry="number"
              onChange={(event) => onChange({ watchlistSeed: event.target.value })}
              data-testid="watchlist-seed"
            />
          )}
        </Field>
        <Field label="Cadence" hint="Which boundaries score the watchlist.">
          {({ id, describedBy }) => (
            <Picker
              id={id}
              describedBy={describedBy}
              value={cadence}
              onChange={(value) => onChange({ watchlistCadence: value })}
              listing={{ kind: 'ready', options: CADENCES.map((option) => ({ ...option })) }}
              placeholder="Choose a cadence"
              empty="No cadences are available."
              surface="the cadence list"
              data-testid="watchlist-cadence"
            />
          )}
        </Field>
      </div>
    </Card>
  );
}
