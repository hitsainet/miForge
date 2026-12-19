/**
 * Chains (ENH-014 PW4; FR-PW4-15, -16; PW4-D8). Before this screen a chain could be created,
 * watched and stopped only by an agent (`forge_create_chain`, `forge_get_chain`,
 * `forge_stop_chain`; sweep rows 6 and 7).
 *
 * - **The list** (`GET /chains`) and **one chain** (`GET /chains/{id}`, opened with `?chain=`):
 *   each stage, its run (a link to the run page), its status and its advance decision.
 * - **Stop chain** (`POST /chains/{id}/stop`): halts the chain and stops its running stage at the
 *   next step boundary; a finished stage answers `already_terminal`.
 * - **New chain**: a name and at least two stages. Each stage is a run definition built in New run
 *   (its own fields), added with "Add as a chain stage"; here each gets its advance rule. Every
 *   stage is validated with `POST /runs/validate` before **Create and start** sends
 *   `POST /chains` with exactly the validated stages.
 */
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { PageHead } from '@/components/layout/PageHead';
import { Button } from '@/components/common/Button';
import { Card } from '@/components/common/Card';
import { FailureNotice } from '@/components/common/FailureNotice';
import { MonoId } from '@/components/common/MonoId';
import { Input } from '@/components/common/Field';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';
import { StatePill } from '@/components/common/Pill';
import { useNavigation } from '@/contexts/NavigationContext';
import type { ApiFailure } from '@/api/errors';
import { validateRun } from '@/api/runs';
import {
  ADVANCE_ON,
  createChain,
  fetchChain,
  listChains,
  stopChain,
  type AdvanceOn,
  type ChainDetail,
  type ChainRow,
  type ChainStopAnswer,
} from '@/api/chains';
import { readStages, writeStages, type StagedDefinition } from './chainStages';

export const CHAINS_TITLE = 'Chains';
export const CHAINS_SUBTITLE =
  'A curriculum of runs: each stage starts from the one before it, when its stop reason says so';

/** `services/chains/tables.py` `CHAIN_TERMINAL`: a finished chain has nothing to stop. */
const TERMINAL = new Set(['completed', 'halted']);

function ChainView({ chainId }: { readonly chainId: string }): ReactNode {
  const navigation = useNavigation();
  const [chain, setChain] = useState<ChainDetail | null>(null);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [stopped, setStopped] = useState<ChainStopAnswer | null>(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(async () => {
    const result = await fetchChain(chainId);
    if (result.ok) setChain(result.value);
    else setFailure(result.failure);
  }, [chainId]);
  useEffect(() => {
    void load();
  }, [load]);

  const stop = async (): Promise<void> => {
    setBusy(true);
    const result = await stopChain(chainId);
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      return;
    }
    setFailure(null);
    setStopped(result.value);
    void load();
  };

  return (
    <Card className="mb-4" data-testid="chain-view">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h2 className="font-medium">
          <MonoId value={chainId} />
        </h2>
        {chain === null ? null : <StatePill state={chain.status} />}
        {chain === null || TERMINAL.has(chain.status) ? null : (
          <Button
            className="text-red"
            disabled={busy}
            onClick={() => void stop()}
            title="Halt the chain; its running stage stops at the next step boundary"
            data-testid="chain-stop-action"
          >
            {busy ? 'Stopping…' : 'Stop chain'}
          </Button>
        )}
      </div>
      {failure === null ? null : <FailureNotice failure={failure} surface="this chain" />}
      {stopped === null ? null : (
        <p className="mb-2 text-hint" data-testid="chain-stop-result">
          {stopped.stage_stop?.already_terminal
            ? `Stage ${stopped.stage_index} had already finished (already_terminal); the chain is halted.`
            : `Stop requested for stage ${stopped.stage_index}: ${stopped.reason}.`}
        </p>
      )}
      {chain === null ? null : (
        <ol className="flex flex-col gap-1" data-testid="chain-stages">
          {chain.stages.map((stage) => (
            <li key={stage.stage_index} className="text-hint">
              Stage {stage.stage_index}: advances on {stage.advance_on.join(', ')} ·{' '}
              {stage.run_id === null ? (
                'not started'
              ) : (
                <button
                  type="button"
                  className="underline"
                  onClick={() => navigation.go('run', { runId: stage.run_id! })}
                >
                  {stage.run_id}
                </button>
              )}{' '}
              {stage.run_status === null ? '' : `· ${stage.run_status}`}
              {stage.advance_decision === null
                ? ''
                : ` · stopped on ${stage.advance_decision.stop_reason}, ${
                    stage.advance_decision.advances ? 'advanced' : 'did not advance'
                  }`}
            </li>
          ))}
        </ol>
      )}
    </Card>
  );
}

function NewChain(): ReactNode {
  const navigation = useNavigation();
  const nameState = usePersistentState<string>(DRAFT_KEYS.chainName, '', {
    version: 1,
    decode: (data) => (typeof data === 'string' ? data : null),
  });
  const name = nameState.value;
  const setName = nameState.set;
  const [stages, setStages] = useState<StagedDefinition[]>(readStages);
  const [checked, setChecked] = useState<{ readonly text: string; readonly ok: boolean[] } | null>(
    null,
  );
  const [failures, setFailures] = useState<Record<number, string>>({});
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [busy, setBusy] = useState(false);

  const save = (next: StagedDefinition[]): void => {
    setStages(next);
    writeStages(next);
  };
  const text = JSON.stringify({ name, stages });
  const allValid =
    checked !== null &&
    checked.text === text &&
    checked.ok.length === stages.length &&
    checked.ok.every(Boolean);

  const validate = async (): Promise<void> => {
    setBusy(true);
    const ok: boolean[] = [];
    const why: Record<number, string> = {};
    for (const [index, stage] of stages.entries()) {
      const result = await validateRun(stage.definition);
      const valid = result.ok && result.value.ok;
      ok.push(valid);
      if (!valid) {
        why[index] = result.ok
          ? result.value.failures.map((f) => f.code).join(', ')
          : result.failure.kind;
      }
    }
    setBusy(false);
    setFailures(why);
    setChecked({ text, ok });
  };

  const create = async (): Promise<void> => {
    setBusy(true);
    const result = await createChain(
      name,
      stages.map((s) => ({ definition: s.definition, advance_on: s.advance_on })),
    );
    setBusy(false);
    if (!result.ok) {
      setFailure(result.failure);
      return;
    }
    save([]);
    nameState.clear();
    navigation.go('chains', { chain: result.value.chain_id });
  };

  return (
    <Card className="mb-4" data-testid="chain-new">
      <h2 className="mb-2 font-medium">New chain</h2>
      <p className="mb-2 text-hint text-dim">
        Build each stage in New run, then choose Add as a chain stage. A chain needs at least two
        stages.
      </p>
      <label className="mb-2 flex flex-col gap-1">
        <span className="text-hint text-dim">Name</span>
        <Input
          entry="new-name"
          value={name}
          onChange={(e) => setName(e.target.value)}
          data-testid="chain-name"
        />
      </label>
      <ol className="flex flex-col gap-2" data-testid="chain-new-stages">
        {stages.map((stage, index) => (
          <li key={index} className="text-hint">
            <div>
              Stage {index}: {String((stage.definition['run_type'] as string | undefined) ?? 'run')}{' '}
              ·{' '}
              {String(
                ((stage.definition['model_source'] as Record<string, unknown> | undefined)?.[
                  'model_id'
                ] as string | undefined) ?? '',
              )}
              {failures[index] === undefined ? null : (
                <span className="text-red" data-testid={`chain-stage-invalid-${index}`}>
                  {' '}
                  · invalid: {failures[index]}
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-2">
              {ADVANCE_ON.map((reason) => (
                <label key={reason} className="inline-flex items-center gap-1">
                  <input
                    type="checkbox"
                    checked={stage.advance_on.includes(reason)}
                    onChange={(e) => {
                      const advance: AdvanceOn[] = e.target.checked
                        ? [...stage.advance_on, reason]
                        : stage.advance_on.filter((r) => r !== reason);
                      save(stages.map((s, i) => (i === index ? { ...s, advance_on: advance } : s)));
                    }}
                    data-testid={`chain-stage-${index}-${reason}`}
                  />
                  {reason}
                </label>
              ))}
              <Button onClick={() => save(stages.filter((_, i) => i !== index))}>
                Remove stage
              </Button>
            </div>
          </li>
        ))}
      </ol>
      <div className="mt-3 flex flex-wrap gap-2">
        <Button onClick={() => navigation.go('new-run')}>Add a stage in New run</Button>
        <Button
          disabled={busy || stages.length === 0}
          onClick={() => void validate()}
          data-testid="chain-validate"
        >
          Validate every stage
        </Button>
        <Button
          variant="primary"
          disabled={busy || !allValid || stages.length < 2 || name.trim() === ''}
          onClick={() => void create()}
          title={stages.length < 2 ? 'A chain needs at least two stages' : undefined}
          data-testid="chain-create"
        >
          Create and start
        </Button>
      </div>
      {failure === null ? null : (
        <FailureNotice failure={failure} surface="the new chain" className="mt-2" />
      )}
    </Card>
  );
}

export function ChainsPage(): ReactNode {
  const navigation = useNavigation();
  const chainId = navigation.params['chain'] ?? null;
  const [chains, setChains] = useState<readonly ChainRow[]>([]);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const load = useCallback(async () => {
    const result = await listChains();
    if (result.ok) {
      setChains(result.value.chains);
      setFailure(null);
    } else setFailure(result.failure);
  }, []);
  useEffect(() => {
    void load();
  }, [load, chainId]);

  return (
    <>
      <PageHead
        title={CHAINS_TITLE}
        subtitle={CHAINS_SUBTITLE}
        actions={<Button onClick={() => void load()}>Re-read the list</Button>}
      />
      {chainId === null ? null : <ChainView key={chainId} chainId={chainId} />}
      <NewChain />
      <Card data-testid="chain-list">
        <h2 className="mb-2 font-medium">Every chain, newest first</h2>
        {failure === null ? null : <FailureNotice failure={failure} surface="the chain list" />}
        {chains.length === 0 && failure === null ? (
          <p className="text-dim">No chain yet.</p>
        ) : (
          <ul className="flex flex-col gap-1">
            {chains.map((chain) => (
              <li key={chain.chain_id}>
                <button
                  type="button"
                  className="underline"
                  onClick={() => navigation.go('chains', { chain: chain.chain_id })}
                  data-testid={`chain-open-${chain.chain_id}`}
                >
                  {chain.name}
                </button>{' '}
                <StatePill state={chain.status} /> · stage {chain.current_stage + 1} of{' '}
                {chain.stage_count}
              </li>
            ))}
          </ul>
        )}
      </Card>
    </>
  );
}
