/**
 * The Hugging Face token card on Settings (modelled on miServer feature 034's card).
 *
 * Paste a token, Test it (who it belongs to, and whether it can read the repositories named -
 * a gated base such as a Llama model), Save it (stored encrypted on the server) or Clear it.
 * The token is never read back: the card shows `hf_…abcd` and which credential an operator's
 * Hub call uses now. An agent's Hub call never uses it, and the card says so.
 */
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Field, Input } from '@/components/common/Field';
import { FailureNotice } from '@/components/common/FailureNotice';
import { formatEt } from '@/components/common/time';
import type { ApiFailure } from '@/api/errors';
import { usePersistentState } from '@/hooks/usePersistentState';
import { DRAFT_KEYS } from '@/stores/draftStorage';
import {
  clearHfToken,
  readHfToken,
  saveHfToken,
  saveHfTokenTestRepos,
  testHfToken,
  type HfTokenSource,
  type HfTokenStatus,
  type HfTokenTestResult,
} from '@/api/hfToken';

const SOURCE_TEXT: Record<HfTokenSource, string> = {
  settings: 'the token saved here',
  env: 'the HF_TOKEN environment variable',
  token_file: 'the Hugging Face token file in the backend',
  none: 'no token: gated and private repositories are refused',
};

const REASON_TEXT: Record<string, string> = {
  gated: 'gated: accept the licence on huggingface.co with this account',
  not_found: 'not found, or private to another account',
  invalid: 'the token was rejected',
  network: 'Hugging Face could not be reached',
  token_failed: 'not checked: the token itself failed',
};

function parseRepos(text: string): string[] {
  return text
    .split(/[\s,]+/)
    .map((repo) => repo.trim())
    .filter((repo) => repo !== '');
}

export function HfTokenCard(): ReactNode {
  const [status, setStatus] = useState<HfTokenStatus | null>(null);
  const [typed, setTyped] = useState('');
  // The repositories to check come back on reload (AC-009.31); the token never does: it stays
  // in component state only and is not part of any draft.
  const reposState = usePersistentState<string>(DRAFT_KEYS.hfTokenTestRepos, '', {
    version: 1,
    decode: (data) => (typeof data === 'string' ? data : null),
  });
  const repos = reposState.value;
  const setRepos = reposState.set;
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const [result, setResult] = useState<HfTokenTestResult | null>(null);
  // The operator's list of repositories an agent may test: an unsaved edit comes back on reload
  // (AC-009.31); `null` means "not edited", so the field shows the server's list.
  const agentReposState = usePersistentState<string | null>(DRAFT_KEYS.hfTokenAgentRepos, null, {
    version: 1,
    decode: (data) => (typeof data === 'string' ? data : null),
  });
  const agentRepos = agentReposState.value;
  const setAgentRepos = agentReposState.set;

  const load = useCallback(async () => {
    const answer = await readHfToken();
    if (answer.ok) setStatus(answer.value);
    else setFailure(answer.failure);
  }, []);

  const agentReposText = agentRepos ?? status?.agent_test_repos?.named.join(' ') ?? '';

  useEffect(() => {
    void load();
  }, [load]);

  const run = async (action: () => Promise<void>): Promise<void> => {
    setBusy(true);
    setFailure(null);
    try {
      await action();
    } finally {
      setBusy(false);
    }
  };

  const onSave = (): Promise<void> =>
    run(async () => {
      const answer = await saveHfToken(typed);
      if (!answer.ok) return setFailure(answer.failure);
      setTyped('');
      setStatus(answer.value);
    });

  const onClear = (): Promise<void> =>
    run(async () => {
      const answer = await clearHfToken();
      if (!answer.ok) return setFailure(answer.failure);
      setResult(null);
      setStatus(answer.value);
    });

  const onSaveAgentRepos = (): Promise<void> =>
    run(async () => {
      const answer = await saveHfTokenTestRepos(parseRepos(agentReposText));
      if (!answer.ok) return setFailure(answer.failure);
      agentReposState.clear();
      setStatus(answer.value);
    });

  const onTest = (): Promise<void> =>
    run(async () => {
      const answer = await testHfToken(parseRepos(repos), typed);
      if (!answer.ok) return setFailure(answer.failure);
      setResult(answer.value);
      await load();
    });

  return (
    <section className="mb-8" data-testid="hf-token-card">
      <h2 className="mb-1 font-semibold">Hugging Face token</h2>
      <p className="mb-3 text-body text-dim">
        Used by every Hub request made for you - saving a base, checking a repository, fetching a
        config or weights - so gated models such as Llama can be read. Stored encrypted; it is never
        shown again. Agents never use it: their Hub requests stay anonymous.
      </p>
      <Card>
        {status === null ? null : (
          <dl className="mb-4 grid grid-cols-[minmax(0,12rem)_1fr] gap-x-4 gap-y-2 text-body">
            <dt className="font-semibold">Saved token</dt>
            <dd data-testid="hf-token-saved">
              {status.stored ? (status.masked ?? 'saved') : 'none'}
              {status.stored_error === null ? null : (
                <span className="text-red"> - cannot be opened ({status.stored_error})</span>
              )}
            </dd>
            <dt className="font-semibold">Hub requests use</dt>
            <dd data-testid="hf-token-source">{SOURCE_TEXT[status.source]}</dd>
            <dt className="font-semibold">Last test</dt>
            <dd data-testid="hf-token-last-test">
              {status.last_verified_at === null
                ? 'never passed'
                : `passed ${formatEt(status.last_verified_at)}${status.user === null ? '' : ` as ${status.user}`}`}
              {status.last_check_error === null ? null : (
                <span className="text-red"> - last failure: {status.last_check_error}</span>
              )}
            </dd>
          </dl>
        )}
        {status !== null && !status.encryption_available ? (
          <p className="mb-3 text-hint text-red" data-testid="hf-token-no-key">
            This installation has no MIFORGE_SETTINGS_ENCRYPTION_KEY, so a token cannot be saved
            here. Add it to the miforge-secrets Secret and restart miforge-backend.
          </p>
        ) : null}
        <Field label="Token" hint="Paste a read token from huggingface.co/settings/tokens.">
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              type="password"
              autoComplete="off"
              entry="secret"
              value={typed}
              onChange={(event) => setTyped(event.target.value)}
              data-testid="hf-token-input"
            />
          )}
        </Field>
        <Field
          label="Repositories to check (optional)"
          hint="org/name, separated by spaces or commas; a gated base is the useful one."
        >
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              entry="id-fallback"
              entryReason="Hub repositories cannot be listed from here."
              value={repos}
              onChange={(event) => setRepos(event.target.value)}
              data-testid="hf-token-test-repos"
            />
          )}
        </Field>
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => void onTest()} disabled={busy} data-testid="hf-token-test">
            Test token
          </Button>
          <Button
            variant="primary"
            onClick={() => void onSave()}
            disabled={busy || typed.trim() === ''}
            data-testid="hf-token-save"
          >
            Save
          </Button>
          <Button
            onClick={() => void onClear()}
            disabled={busy || status?.stored !== true}
            data-testid="hf-token-clear"
          >
            Clear
          </Button>
        </div>
        <Field
          label="Repositories agents may test"
          hint="An agent may test the saved token only against these (org/name, separated by spaces or commas) and repositories named by a request you approved. Your own tests are not limited."
        >
          {({ id, describedBy }) => (
            <Input
              id={id}
              aria-describedby={describedBy}
              entry="id-fallback"
              entryReason="Hub repositories cannot be listed from here."
              value={agentReposText}
              onChange={(event) => setAgentRepos(event.target.value)}
              data-testid="hf-token-agent-repos"
            />
          )}
        </Field>
        {(status?.agent_test_repos?.approved.length ?? 0) === 0 ? null : (
          <p className="mb-3 text-hint text-dim" data-testid="hf-token-agent-repos-approved">
            Also allowed, from approved requests: {status?.agent_test_repos?.approved.join(', ')}
          </p>
        )}
        <div className="flex flex-wrap gap-2">
          <Button
            onClick={() => void onSaveAgentRepos()}
            disabled={busy || agentRepos === null}
            data-testid="hf-token-agent-repos-save"
          >
            Save agent repositories
          </Button>
        </div>
        {failure === null ? null : (
          <FailureNotice failure={failure} surface="The Hugging Face token" className="mt-3" />
        )}
        {result === null ? null : (
          <div className="mt-3 text-body" data-testid="hf-token-result">
            <p>
              {result.ok
                ? `Valid${result.user === null ? '' : ` - belongs to ${result.user}`}.`
                : `Failed: ${REASON_TEXT[result.reason ?? ''] ?? result.reason}.`}
            </p>
            {result.repos.length === 0 ? null : (
              <ul className="mt-1">
                {result.repos.map((repo) => (
                  <li key={repo.repo} data-testid={`hf-token-repo-${repo.repo}`}>
                    {repo.repo}:{' '}
                    {repo.accessible
                      ? 'readable'
                      : (REASON_TEXT[repo.reason ?? ''] ?? repo.reason ?? 'not readable')}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </Card>
    </section>
  );
}
