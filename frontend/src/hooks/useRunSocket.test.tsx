/**
 * The run page's socket subscription (FR-009.4; train PW4 review, PW4-G1).
 *
 * The hook used to emit `join {room}`, an event no backend handler takes (the server's is
 * `subscribe_run {run_id}`, `backend/src/api/sockets.py`), and to report `connected` before
 * anything was joined. So the run page polled at the slower connected cadence while no run
 * event could reach it. These tests drive the hook through an injected socket and pin the
 * event, the payload, the count, and that `connected` follows only the server's confirmation of
 * this run's room. The backend side is pinned by the parity guard's socket test (every mounted
 * emit names a handler).
 */
import { describe, expect, it, vi } from 'vitest';
import { renderHook } from '@testing-library/react';
import type { Socket } from 'socket.io-client';
import { runRoom, useRunSocket } from './useRunSocket';

type Listener = (...args: unknown[]) => void;

function fakeSocket() {
  const listeners = new Map<string, Listener[]>();
  const emits: { event: string; payload: unknown; ack: Listener | undefined }[] = [];
  const socket = {
    on: vi.fn((event: string, fn: Listener) => {
      listeners.set(event, [...(listeners.get(event) ?? []), fn]);
      return socket;
    }),
    off: vi.fn((event: string, fn: Listener) => {
      listeners.set(
        event,
        (listeners.get(event) ?? []).filter((f) => f !== fn),
      );
      return socket;
    }),
    emit: vi.fn((event: string, payload: unknown, ack?: Listener) => {
      emits.push({ event, payload, ack });
      return socket;
    }),
    disconnect: vi.fn(),
  };
  const fire = (event: string, ...args: unknown[]): void => {
    for (const fn of listeners.get(event) ?? []) fn(...args);
  };
  return { socket, emits, fire };
}

function mount(runId: string | null) {
  const fake = fakeSocket();
  const onEvent = vi.fn();
  const onTransport = vi.fn();
  const connect = vi.fn(() => fake.socket as unknown as Socket);
  const view = renderHook(() => useRunSocket({ runId, onEvent, onTransport, connect }));
  return { ...fake, onEvent, onTransport, connect, view };
}

describe('[useRunSocket]', () => {
  it('should subscribe to the run by the server handler name, once per connect', () => {
    const { fire, emits, onTransport } = mount('run-7');
    expect(emits).toEqual([]);
    fire('connect');
    expect(emits.map(({ event, payload }) => [event, payload])).toEqual([
      ['subscribe_run', { run_id: 'run-7' }],
    ]);
    // Not connected until the server says it joined this run's room.
    expect(onTransport).not.toHaveBeenCalled();
  });

  it('should report connected only when the server confirms this run room', () => {
    const { fire, emits, onTransport } = mount('run-7');
    fire('connect');
    emits[0]?.ack?.({ room: runRoom('run-7') });
    expect(onTransport).toHaveBeenLastCalledWith('connected');
    expect(onTransport).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['another room', { room: runRoom('run-8') }],
    ['a refusal', { error: { code: 'run_id_required', message: 'Name a run_id.', details: {} } }],
    ['no answer body', null],
  ])('should report disconnected when the server answers %s', (_case, ack) => {
    const { fire, emits, onTransport } = mount('run-7');
    fire('connect');
    emits[0]?.ack?.(ack);
    expect(onTransport).toHaveBeenLastCalledWith('disconnected');
    expect(onTransport).not.toHaveBeenCalledWith('connected');
  });

  it('should re-subscribe after a reconnect, and report a drop', () => {
    const { fire, emits, onTransport } = mount('run-7');
    fire('connect');
    fire('disconnect');
    expect(onTransport).toHaveBeenLastCalledWith('disconnected');
    fire('connect');
    expect(emits.map(({ event }) => event)).toEqual(['subscribe_run', 'subscribe_run']);
  });

  it('should pass each run event to onEvent, and connect to nothing without a run', () => {
    const { fire, onEvent } = mount('run-7');
    fire('boundary', { step: 3, loss: 0.5 });
    expect(onEvent).toHaveBeenCalledWith({ name: 'boundary', payload: { step: 3, loss: 0.5 } });
    const none = mount(null);
    expect(none.connect).not.toHaveBeenCalled();
  });
});
