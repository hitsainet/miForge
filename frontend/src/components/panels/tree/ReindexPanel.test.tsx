import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

const reindex = vi.fn();
vi.mock('@/api/checkpoints', () => ({ reindexAll: () => reindex() }));
vi.mock('@/api/errors', () => ({
  describeFailure: (f: { message: string }) => f.message,
}));

import { ReindexPanel } from './ReindexPanel';

const ANSWER = {
  root: '/data/checkpoints',
  indexed: { checkpoints: 3, adapters: 2, batches: 7 },
  refused: [{ item: 'f11w2-r4', code: 'run_log_absent', message: 'No run log' }],
  anomalies: [],
};

describe('ReindexPanel', () => {
  beforeEach(() => reindex.mockReset());

  it('asks first, then sends once and lists what was indexed and refused', async () => {
    reindex.mockResolvedValue({ ok: true, value: ANSWER });
    const onDone = vi.fn();
    render(<ReindexPanel onDone={onDone} />);
    fireEvent.click(screen.getByTestId('reindex-start'));
    expect(reindex).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId('reindex-confirm'));
    await waitFor(() => expect(onDone).toHaveBeenCalledTimes(1));
    expect(reindex).toHaveBeenCalledTimes(1);
    const status = screen.getByTestId('reindex-result').textContent ?? '';
    expect(status).toMatch(/checkpoints 3, adapters 2, batches 7/);
    expect(status).toMatch(/f11w2-r4 — run_log_absent: No run log/);
  });

  it('renders the server refusal', async () => {
    reindex.mockResolvedValue({ ok: false, failure: { message: 'checkpoint_root_absent' } });
    render(<ReindexPanel />);
    fireEvent.click(screen.getByTestId('reindex-start'));
    fireEvent.click(screen.getByTestId('reindex-confirm'));
    await waitFor(() =>
      expect(screen.getByRole('alert').textContent).toBe('checkpoint_root_absent'),
    );
  });
});
