import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { PeakMemoryRow } from '../run/PeakMemoryRow';
import { EMPTY_DRAFT, buildBody } from './draft';

describe('max_tokens (operator decision 2026-12-20)', () => {
  it('is sent as run_configuration.max_tokens', () => {
    const body = buildBody({ ...EMPTY_DRAFT, sequenceLimit: '1024' });
    expect((body['run_configuration'] as Record<string, unknown>)['max_tokens']).toBe(1024);
  });

  it('is left out when empty, so nothing is cut', () => {
    const body = buildBody(EMPTY_DRAFT);
    expect(body['run_configuration'] ?? {}).not.toHaveProperty('max_tokens');
  });
});

describe('PeakMemoryRow', () => {
  it('shows the measured peak', () => {
    render(
      <PeakMemoryRow
        peak={{
          allocated_bytes: 1,
          reserved_bytes: 2,
          allocated_gib: 15.8,
          reserved_gib: 16.5,
        }}
      />,
    );
    expect(screen.getByTestId('run-peak-memory-value').textContent).toBe(
      '15.8 GiB allocated, 16.5 GiB reserved',
    );
  });

  it('says not measured when there is none', () => {
    render(<PeakMemoryRow peak={null} />);
    expect(screen.getByTestId('run-peak-memory-absent')).toBeTruthy();
  });
});
