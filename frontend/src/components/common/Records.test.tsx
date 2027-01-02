/**
 * The read-only records panels (UI and MCP parity, 2026-12-21): each record reads the route its
 * MCP twin reads, once, and shows the answer as text; a refusal shows as a failure notice.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { RunRecords } from '@/components/panels/run/RunRecords';
import { WspRecords, WspRunRecords } from '@/components/panels/wsp/WspRecords';
import {
  ApprovalRecords,
  CheckpointRecords,
  PackRecords,
  PartRecords,
  SystemRecords,
} from '@/components/panels/records/SuiteRecords';

let sent: string[];
let refuse: string | null;
const originalFetch = globalThis.fetch;

beforeEach(() => {
  sent = [];
  refuse = null;
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://local');
    sent.push(url.pathname);
    if (refuse !== null && url.pathname === refuse)
      return new Response(
        JSON.stringify({ error: { code: 'not_found', message: 'No such thing.' } }),
        {
          status: 404,
          headers: { 'content-type': 'application/json' },
        },
      );
    return new Response(JSON.stringify({ answered: url.pathname }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  }) as typeof fetch;
});

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
});

/** [record key, params, the path it must read]. */
type Case = readonly [string, Readonly<Record<string, string>>, string];

async function readEach(node: ReactNode, testId: string, cases: readonly Case[]): Promise<void> {
  render(node);
  fireEvent.click(screen.getByTestId(`${testId}-toggle`));
  for (const [key, params, path] of cases) {
    const row = `${testId}-${key}`;
    for (const [name, value] of Object.entries(params))
      fireEvent.change(screen.getByTestId(`${row}-${name}`), { target: { value } });
    const before = sent.length;
    fireEvent.click(screen.getByTestId(`${row}-read`));
    const text = await screen.findByTestId(`${row}-text`);
    expect(sent.slice(before)).toEqual([path]);
    expect(JSON.parse(text.textContent ?? '')).toEqual({ answered: path });
  }
}

describe('records panels', () => {
  it('reads nothing until opened and asked', () => {
    render(<SystemRecords />);
    fireEvent.click(screen.getByTestId('system-records-toggle'));
    expect(sent).toEqual([]);
  });

  it('a record that needs a name cannot be read without one', () => {
    render(<PartRecords />);
    fireEvent.click(screen.getByTestId('part-records-toggle'));
    expect((screen.getByTestId('part-records-part-read') as HTMLButtonElement).disabled).toBe(true);
  });

  it('shows a refusal as a failure notice', async () => {
    refuse = '/api/v1/parts/p1';
    render(<PartRecords />);
    fireEvent.click(screen.getByTestId('part-records-toggle'));
    fireEvent.change(screen.getByTestId('part-records-part-part'), { target: { value: 'p1' } });
    fireEvent.click(screen.getByTestId('part-records-part-read'));
    expect(await screen.findByText(/No such thing/)).toBeTruthy();
  });

  it('run records', async () => {
    await readEach(<RunRecords runId="r1" />, 'run-records', [
      ['definition', {}, '/api/v1/runs/r1/definition'],
      ['review', {}, '/api/v1/runs/r1/review'],
      ['stop-conditions', {}, '/api/v1/runs/r1/stop-conditions'],
      ['boundaries', {}, '/api/v1/runs/r1/boundaries'],
      ['scores-at-step', { step: '40' }, '/api/v1/runs/r1/scores/40'],
      ['batch', { batch: 'abc' }, '/api/v1/runs/r1/batches/abc'],
      ['checkpoint-lineage', { step: '40' }, '/api/v1/runs/r1/checkpoints/40/lineage'],
    ]);
  });

  it('WSP records', async () => {
    await readEach(<WspRecords />, 'wsp-records', [
      ['providers', {}, '/api/v1/wsp/providers'],
      ['heldout-uses', {}, '/api/v1/wsp/heldout-uses'],
      ['candidates', {}, '/api/v1/wsp/candidates'],
      ['candidate', { candidate: 'wspc_1' }, '/api/v1/wsp/candidates/wspc_1'],
      [
        'candidate-run-document',
        { candidate: 'wspc_1' },
        '/api/v1/wsp/candidates/wspc_1/run-document',
      ],
      ['candidate-verdict', { candidate: 'wspc_1' }, '/api/v1/wsp/candidates/wspc_1/verdict'],
      ['program', { program: 'c0ffee' }, '/api/v1/wsp/programs/c0ffee'],
    ]);
  });

  it('WSP run records', async () => {
    await readEach(<WspRunRecords runId="wsp_1" />, 'wsp-run-records', [
      ['ledger', {}, '/api/v1/wsp/runs/wsp_1/ledger'],
      ['record', {}, '/api/v1/wsp/runs/wsp_1/record'],
    ]);
  });

  it('approval records', async () => {
    await readEach(<ApprovalRecords />, 'approval-records', [
      ['actions', {}, '/api/v1/approvals/actions'],
      ['approval', { approval: 'apr_1' }, '/api/v1/approvals/apr_1'],
    ]);
  });

  it('system records', async () => {
    await readEach(<SystemRecords />, 'system-records', [
      ['health', {}, '/api/health'],
      ['refresh-modes', {}, '/api/v1/refresh-modes'],
      ['midataworks-status', {}, '/api/v1/midataworks/status'],
      ['midataworks-parts', {}, '/api/v1/midataworks/available-parts'],
      ['purges', {}, '/api/v1/purges'],
    ]);
  });

  it('part, pack and checkpoint records', async () => {
    await readEach(<PartRecords />, 'part-records', [['part', { part: 'p1' }, '/api/v1/parts/p1']]);
    cleanup();
    await readEach(<PackRecords packId="pk" version="1.0.0" />, 'pack-records-pk-1.0.0', [
      ['pack', {}, '/api/v1/packs/pk/versions/1.0.0'],
      ['validity', {}, '/api/v1/packs/pk/versions/1.0.0/validity'],
      ['export', {}, '/api/v1/packs/pk/versions/1.0.0/export'],
    ]);
    cleanup();
    await readEach(<CheckpointRecords />, 'checkpoint-records', [
      ['checkpoints', {}, '/api/v1/checkpoints'],
      ['adapters', {}, '/api/v1/adapters'],
    ]);
  });
});

it('waits for nothing it was not asked', async () => {
  render(<WspRecords />);
  await waitFor(() => expect(sent).toEqual([]));
});
