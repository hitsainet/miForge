/**
 * Which weights these are, as a lens would record them (feature 024).
 *
 * Shown on a checkpoint's or an adapter's manifest and on an attached run. Every value is the
 * server's, read from the artifact's manifest (or, for an attached run, from miServer's status);
 * a value that is not recorded is shown with its reason, never filled in.
 */
import type { ReactNode } from 'react';
import { MonoId } from '@/components/common/MonoId';
import { HelpLink } from '@/components/help/HelpLink';
import type { WeightsIdentity, WeightsOrigin } from '@/api/jlens';

export const ORIGIN_WORDS: Readonly<Record<WeightsOrigin, string>> = {
  hub: 'a Hugging Face Hub download',
  checkpoint: 'a miForge checkpoint',
  merge: 'a miForge checkpoint with an adapter merged in',
  adapter: 'a miForge adapter',
  miserver_resident: "miServer's resident model, trained in place by this run",
};

/** The reasons a value is null, in words. An unknown reason is shown as the server sent it. */
export const REASON_WORDS: Readonly<Record<string, string>> = {
  revision_unrecorded: 'not recorded',
  unquantized: 'none (written unquantized)',
  quantization_unrecorded: 'not recorded',
  dtype_unrecorded: 'not recorded',
  counted_not_hashed: 'counted, not hashed',
  commits_not_recorded: 'not recorded',
  hub_identified_by_revision: 'named by its revision',
};

export const IDENTITY_HELP =
  'A lens is checked against weights by this identity: the app holding the lens compares the ' +
  'identity it recorded with the one loaded now, and any difference means the lens may not ' +
  'hold. miForge never clears or refreshes a lens.';

function Reason({ identity, field }: { identity: WeightsIdentity; field: string }): ReactNode {
  const reason = identity.unrecorded[field];
  return (
    <span className="text-dim" data-unrecorded={reason ?? 'unstated'}>
      {reason === undefined ? 'not recorded' : (REASON_WORDS[reason] ?? reason)}
    </span>
  );
}

function Fact({ term, children }: { term: string; children: ReactNode }): ReactNode {
  return (
    <div>
      <dt className="inline text-dim">{term}: </dt>
      <dd className="inline">{children}</dd>
    </div>
  );
}

export function WeightsIdentityRow({
  identity,
}: {
  readonly identity: WeightsIdentity | null | undefined;
}): ReactNode {
  if (identity === null || identity === undefined) return null;
  return (
    <div className="mb-3 rounded-control border border-line p-2" data-testid="weights-identity">
      <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-hint text-text">Weights identity</div>
        <HelpLink topic="jlens" />
      </div>
      <p className="mb-2 text-hint text-dim" data-testid="weights-identity-help">
        {IDENTITY_HELP}
      </p>
      <dl className="grid grid-cols-1 gap-x-6 gap-y-0.5 text-hint sm:grid-cols-2">
        <Fact term="origin">
          {identity.origin === null ? (
            <Reason identity={identity} field="origin" />
          ) : (
            <span data-testid="weights-identity-origin">{ORIGIN_WORDS[identity.origin]}</span>
          )}
        </Fact>
        <Fact term="model">
          <MonoId value={identity.repo_id} />
        </Fact>
        <Fact term="weights">
          {identity.weights_sha256 === null ? (
            <Reason identity={identity} field="weights_sha256" />
          ) : (
            <MonoId value={identity.weights_sha256} truncateTo={12} />
          )}
        </Fact>
        <Fact term="revision">
          {identity.revision === null ? (
            <Reason identity={identity} field="revision" />
          ) : (
            <MonoId value={identity.revision} truncateTo={12} />
          )}
        </Fact>
        <Fact term="data type">
          {identity.dtype === null ? <Reason identity={identity} field="dtype" /> : identity.dtype}
        </Fact>
        <Fact term="quantization">
          {identity.quantization === null ? (
            <Reason identity={identity} field="quantization" />
          ) : (
            identity.quantization
          )}
        </Fact>
        {identity.base === null ? null : (
          <Fact term="base">
            <MonoId value={identity.base.repo_id} />
            {identity.base.manifest_sha256 === null ? (
              <span className="ml-1 text-dim" data-testid="weights-identity-base-revision">
                (revision {REASON_WORDS['revision_unrecorded']})
              </span>
            ) : (
              <span className="ml-1">
                (manifest <MonoId value={identity.base.manifest_sha256} truncateTo={8} />)
              </span>
            )}
          </Fact>
        )}
        <Fact term="commits since load">
          {identity.commits_since_load === null ? (
            <Reason identity={identity} field="commits_since_load" />
          ) : (
            <span data-testid="weights-identity-commits">
              {identity.commits_since_load}
              {identity.origin === 'miserver_resident' ? (
                <span className="ml-1 text-dim">(counted, not hashed)</span>
              ) : null}
            </span>
          )}
        </Fact>
      </dl>
    </div>
  );
}
