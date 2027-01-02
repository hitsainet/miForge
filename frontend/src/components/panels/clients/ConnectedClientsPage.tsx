/**
 * Connected clients (feature 023; ENH-015 FR-14 to FR-17; Q1 a, Q3 a).
 *
 * Every MCP client the operator approved, with who approved it and when, and when and from where
 * it was last used. **Revoke** ends one client's tokens at once; the others keep working. **Add a
 * client that cannot connect itself** issues a per-client key, shown once.
 *
 * Its own navigation entry, not a tab of Approvals (Q1 a). UI only: no MCP tool reads or changes it.
 * Every value is a React text node; nothing here sets inner HTML.
 */
import { useCallback, useState, type ReactNode } from 'react';
import { Copy } from 'lucide-react';
import { PageHead } from '@/components/layout/PageHead';
import { Button } from '@/components/common/Button';
import { Card } from '@/components/common/Card';
import { Pill } from '@/components/common/Pill';
import { MonoId } from '@/components/common/MonoId';
import { LocalTimeText } from '@/components/common/LocalTime';
import { FailureNotice } from '@/components/common/FailureNotice';
import { copyText } from '@/components/common/clipboard';
import type { ApiFailure } from '@/api/errors';
import { usePolledRead } from '@/hooks/usePolledRead';
import {
  issueClientKey,
  listConnectedClients,
  revokeConnectedClient,
  type ConnectedClient,
  type IssuedKey,
} from '@/api/mcpClients';

export const CLIENTS_TITLE = 'Connected clients';
export const CLIENTS_SUBTITLE =
  'The AI clients you approved to use miForge’s tools. Revoke one and only that client stops.';

export const REVOKED_REASON: Readonly<Record<string, string>> = {
  operator: 'Revoked by you',
  refresh_token_reuse: 'Revoked: a used sign-in was presented again',
  authorization_code_reuse: 'Revoked: a one-time code was presented again',
};

function ClientRow({
  client,
  onRevoked,
}: {
  readonly client: ConnectedClient;
  readonly onRevoked: () => void;
}): ReactNode {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  const id = client.client_id;
  const revoke = async (): Promise<void> => {
    setBusy(true);
    const result = await revokeConnectedClient(id);
    setBusy(false);
    if (result.ok) {
      setConfirming(false);
      onRevoked();
    } else {
      setFailure(result.failure);
    }
  };
  return (
    <Card as="li" className="flex flex-col gap-2" data-testid={`client-${id}`}>
      <div className="flex flex-wrap items-center gap-3">
        <span className="font-semibold wrap-break-word">{client.client_name}</span>
        <Pill tone={client.status === 'active' ? 'green' : 'neutral'}>
          {client.status === 'active' ? 'Connected' : 'Revoked'}
        </Pill>
        <Pill tone="neutral">{client.kind === 'key' ? 'Key' : 'Connected itself'}</Pill>
      </div>
      <dl className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)] gap-x-4 gap-y-1 text-body">
        {client.redirect_uris.length > 0 ? (
          <>
            <dt className="text-dim">Returns to</dt>
            <dd className="min-w-0 wrap-break-word">{client.redirect_uris.join(', ')}</dd>
          </>
        ) : null}
        <dt className="text-dim">Approved</dt>
        <dd className="min-w-0">
          <LocalTimeText iso={client.approved_at} /> by {client.approved_by}
        </dd>
        <dt className="text-dim">Last used</dt>
        <dd className="min-w-0 wrap-break-word" data-testid={`client-last-used-${id}`}>
          {client.last_used_at === null ? (
            'Not used yet'
          ) : (
            <>
              <LocalTimeText iso={client.last_used_at} />
              {client.last_source_address === null ? '' : ` from ${client.last_source_address}`}
            </>
          )}
        </dd>
        {client.status === 'revoked' && client.revoked_at !== null ? (
          <>
            <dt className="text-dim">Revoked</dt>
            <dd className="min-w-0">
              <LocalTimeText iso={client.revoked_at} />{' '}
              {REVOKED_REASON[client.revoked_reason ?? ''] ?? ''}
            </dd>
          </>
        ) : null}
        <dt className="text-dim">Client id</dt>
        <dd className="min-w-0">
          <MonoId value={id} />
        </dd>
      </dl>
      {failure === null ? null : (
        <FailureNotice failure={failure} surface="the revoke" data-testid={`client-error-${id}`} />
      )}
      {client.status !== 'active' ? null : confirming ? (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-body">Revoke {client.client_name}? It stops at once.</span>
          <Button
            variant="primary"
            disabled={busy}
            onClick={() => void revoke()}
            data-testid={`confirm-revoke-${id}`}
          >
            Revoke client
          </Button>
          <Button disabled={busy} onClick={() => setConfirming(false)}>
            Cancel
          </Button>
        </div>
      ) : (
        <div>
          <Button onClick={() => setConfirming(true)} data-testid={`revoke-${id}`}>
            Revoke
          </Button>
        </div>
      )}
    </Card>
  );
}

function IssuedKeyNotice({
  issued,
  onDone,
}: {
  readonly issued: IssuedKey;
  readonly onDone: () => void;
}): ReactNode {
  const [copied, setCopied] = useState(false);
  return (
    <Card className="flex flex-col gap-2" data-testid="issued-key">
      <p className="font-semibold">Key for {issued.client_name}</p>
      <p className="text-body text-amber" role="note">
        This key is shown once. Copy it into the client now; miForge keeps only a fingerprint of it
        and cannot show it again. Revoke the client here to stop it.
      </p>
      <input
        readOnly
        aria-label="The client's key"
        className="w-full min-w-0 rounded-control border border-line bg-panel px-3 py-2 font-mono text-ident"
        value={issued.key}
        data-testid="issued-key-value"
        onFocus={(event) => event.currentTarget.select()}
      />
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => void copyText(issued.key).then(setCopied)}>
          <Copy size={14} aria-hidden="true" /> {copied ? 'Copied' : 'Copy key'}
        </Button>
        <Button variant="primary" onClick={onDone} data-testid="issued-key-done">
          I have copied it
        </Button>
      </div>
    </Card>
  );
}

function AddKeyClient({ onIssued }: { readonly onIssued: (key: IssuedKey) => void }): ReactNode {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<ApiFailure | null>(null);
  if (!open) {
    return (
      <div>
        <Button onClick={() => setOpen(true)} data-testid="add-key-client">
          Add a client that cannot connect itself
        </Button>
      </div>
    );
  }
  const issue = async (): Promise<void> => {
    setBusy(true);
    const result = await issueClientKey(name.trim());
    setBusy(false);
    if (result.ok) {
      setOpen(false);
      setName('');
      setFailure(null);
      onIssued(result.value);
    } else {
      setFailure(result.failure);
    }
  };
  return (
    <Card className="flex flex-col gap-2" data-testid="add-key-form">
      <p className="text-body">
        Only for a client that cannot connect itself with one Approve click. miForge makes a key for
        it, shown once; the client sends it as its bearer token.
      </p>
      <label className="flex flex-col gap-1 text-body">
        Client name
        <input
          type="text"
          className="min-w-0 rounded-control border border-line bg-panel px-3 py-2 text-body"
          maxLength={200}
          value={name}
          onChange={(event) => setName(event.target.value)}
          data-testid="add-key-name"
        />
      </label>
      {failure === null ? null : <FailureNotice failure={failure} surface="the key" />}
      <div className="flex flex-wrap gap-2">
        <Button
          variant="primary"
          disabled={busy || name.trim() === ''}
          onClick={() => void issue()}
          data-testid="add-key-issue"
        >
          Make the key
        </Button>
        <Button disabled={busy} onClick={() => setOpen(false)}>
          Cancel
        </Button>
      </div>
    </Card>
  );
}

/** How often the list re-reads, so "last used" stays current while the page is open. */
export const CLIENTS_POLL_MS = 15_000;

export function ConnectedClientsPage(): ReactNode {
  const [issued, setIssued] = useState<IssuedKey | null>(null);
  // A new read after a revoke or a new key: the poll restarts when `load` changes.
  const [version, setVersion] = useState(0);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `version` is the re-read trigger
  const read = useCallback(() => listConnectedClients(), [version]);
  const polled = usePolledRead(read, CLIENTS_POLL_MS);
  const clients = polled.value?.clients ?? null;
  const failure = polled.failure;
  const load = (): void => setVersion((n) => n + 1);
  return (
    <>
      <PageHead title={CLIENTS_TITLE} subtitle={CLIENTS_SUBTITLE} />
      <div className="flex flex-col gap-4">
        <p className="text-body text-dim">
          A client connects itself: add miForge&apos;s MCP address to it, open the link it shows,
          then approve the request in Approvals. See the manual&apos;s “Connect a client”.
        </p>
        {issued === null ? (
          <AddKeyClient
            onIssued={(key) => {
              setIssued(key);
              load();
            }}
          />
        ) : (
          <IssuedKeyNotice issued={issued} onDone={() => setIssued(null)} />
        )}
        {failure === null ? null : (
          <FailureNotice failure={failure} surface="the connected clients" />
        )}
        {clients === null ? null : clients.length === 0 ? (
          <p className="text-body text-dim" data-testid="clients-empty">
            No client is connected yet.
          </p>
        ) : (
          <ul className="flex flex-col gap-3" data-testid="clients-list">
            {clients.map((client) => (
              <ClientRow key={client.client_id} client={client} onRevoked={load} />
            ))}
          </ul>
        )}
      </div>
    </>
  );
}
