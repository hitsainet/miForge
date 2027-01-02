/**
 * A saved base names its origin wherever checkpoints are shown (024 11.2 option A; operator rule
 * 2026-11-29, UI and MCP parity): the tree node, the checkpoint records, and the wire translation.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { TreeNode } from '@/components/panels/tree/TreeNode';
import { toTreeResponse } from '@/api/tree';
import type { ImportedFrom, TreeNode as TreeNodeModel } from '@/types/tree';
import type { CheckpointRow } from '@/types/run';

vi.mock('@/api/checkpoints', () => ({ fetchCheckpoints: vi.fn() }));
import { fetchCheckpoints } from '@/api/checkpoints';
import { CheckpointRecords } from '@/components/panels/records/SuiteRecords';

const HUB = {
  source_kind: 'hub',
  source: 'meta-llama/Llama-3.1-8B-Instruct',
  revision: '0e9e39f249a16976918f6564b8830bc894c89659',
  source_weights_sha256: 'a'.repeat(64),
};
const LOCAL = {
  source_kind: 'local_directory',
  source: '/models/qwen3-4b',
  revision: null,
  source_weights_sha256: 'b'.repeat(64),
};

function node(name: string, imported_from: ImportedFrom | null): TreeNodeModel {
  return {
    name,
    kind: 'checkpoint',
    run_id: 'run-a',
    step: 0,
    domain: null,
    domain_state: 'asserted_null',
    parent: { target: null, state: 'root' },
    merged: null,
    merged_verification: null,
    run_indexed: true,
    test: null,
    manifest_sha256: null,
    path: 'checkpoints/x',
    imported_from,
  };
}

function row(
  name: string,
  signal_source: string | null,
  imported_from: object | null = null,
): CheckpointRow {
  return {
    name,
    run_id: 'run-a',
    step: 0,
    domain: null,
    domain_state: 'asserted_null',
    domain_display: 'no domain',
    signal_source,
    imported_from: imported_from as ImportedFrom | null,
    parent: null,
    base_model: 'm',
    merged_adapter: null,
    weights_sha256: null,
    manifest_sha256: null,
    selector_hash: null,
    grader_hash: null,
    test: null,
    retention: null,
    path: 'p',
    created_at: '2026-12-25T00:00:00Z',
  };
}

describe('[BaseOrigin] in the checkpoint tree', () => {
  it('should name the Hub repository and short revision of a Hub saved base', () => {
    render(<TreeNode node={node('hub-base', HUB as ImportedFrom)} />);
    expect(screen.getByTestId('tree-node-hub-base')).toHaveTextContent(
      'Saved base · Hub meta-llama/Llama-3.1-8B-Instruct @ 0e9e39f2',
    );
  });

  it('should name the directory of a local saved base', () => {
    render(<TreeNode node={node('dir-base', LOCAL as ImportedFrom)} />);
    expect(screen.getByTestId('tree-node-dir-base')).toHaveTextContent(
      'Saved base · local directory /models/qwen3-4b',
    );
  });

  it('should show no origin on a trained checkpoint', () => {
    render(<TreeNode node={node('trained', null)} />);
    expect(screen.getByTestId('tree-node-trained')).not.toHaveTextContent('Saved base');
    expect(screen.queryByTestId('base-origin')).toBeNull();
  });

  it('should carry imported_from through the wire translation', () => {
    const wire = {
      nodes: [
        { ...node('hub-base', null), imported_from: HUB },
        { ...node('trained', null), imported_from: null },
      ],
      page: { limit: 50, offset: 0, total: 2 },
    };
    const result = toTreeResponse(wire);
    if (!result.ok) throw new Error('malformed');
    const tree = result.value;
    expect(tree.nodes[0]?.imported_from?.source).toBe('meta-llama/Llama-3.1-8B-Instruct');
    expect(tree.nodes[1]?.imported_from).toBeNull();
  });
});

describe('[CheckpointRecords] source lines', () => {
  it('should name each row origin or signal source', async () => {
    vi.mocked(fetchCheckpoints).mockResolvedValue({
      ok: true,
      value: {
        checkpoints: [
          row('hub-base', null, HUB),
          row('dir-base', null, LOCAL),
          row('trained', 'corpus'),
        ],
        count: 3,
        total: 3,
      },
    } as never);
    render(<CheckpointRecords />);
    fireEvent.click(screen.getByTestId('checkpoint-records-toggle'));
    fireEvent.click(screen.getByTestId('checkpoint-records-checkpoints-read'));
    const summary = await waitFor(() =>
      screen.getByTestId('checkpoint-records-checkpoints-summary'),
    );
    const lines = Array.from(summary.querySelectorAll('li')).map((li) => li.textContent);
    expect(lines).toEqual([
      'hub-base · Saved base · Hub meta-llama/Llama-3.1-8B-Instruct @ 0e9e39f2',
      'dir-base · Saved base · local directory /models/qwen3-4b',
      'trained · signal source corpus',
    ]);
  });
});
