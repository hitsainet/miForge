/**
 * The UI call index (ENH-014 PW0 FR-6, FR-7; Q-A1 to Q-A3).
 *
 * 1. The committed `frontend/parity/ui-call-index.json` is what the generator writes now (drift),
 *    and two runs write the same bytes.
 * 2. On a fixture tree written here, the generator counts a call only when its component is
 *    mounted from the entry module, resolves finite unions and path helpers, and reports a free
 *    path, a part-segment value and a stray `fetch` as unresolved.
 *
 * The generator runs as the CLI CI runs (`node scripts/parity-index.mjs`), not imported.
 */
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';

const FRONTEND = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join(FRONTEND, 'scripts', 'parity-index.mjs');

interface Call {
  readonly method: string;
  readonly path: string;
  readonly body: string;
  readonly body_keys: readonly string[];
  readonly site: string;
  readonly chain?: readonly string[];
}
interface Index {
  readonly calls: readonly Call[];
  readonly defined_not_mounted: readonly Call[];
  readonly socket_emits: readonly { readonly event: string | null; readonly site: string }[];
  readonly unresolved: readonly { readonly site: string; readonly reason: string }[];
}

function generate(root?: string): string {
  return execFileSync(process.execPath, [SCRIPT, ...(root ? ['--root', root] : [])], {
    encoding: 'utf8',
    maxBuffer: 64 << 20,
  });
}

const fixtures: string[] = [];
afterAll(() => {
  for (const dir of fixtures) fs.rmSync(dir, { recursive: true, force: true });
});

const CLIENT = `
type Method = 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE';
export async function request(method: Method, path: string, body?: unknown): Promise<unknown> {
  return (await fetch('/api' + path, { method, body: JSON.stringify(body) })).json();
}
export const apiGet = (path: string): Promise<unknown> => request('GET', path);
export const apiPost = (path: string, body?: unknown): Promise<unknown> => request('POST', path, body);
export const apiPatch = (path: string, body?: unknown): Promise<unknown> => request('PATCH', path, body);
export const apiDelete = (path: string): Promise<unknown> => request('DELETE', path);
`;

const THINGS = `
import { apiDelete, apiPatch, apiPost, request } from './client';
const V1 = '/v1';
export const THING = (id: string): string => \`\${V1}/things/\${encodeURIComponent(id)}\`;
export type Verb = 'open' | 'close';
export const live = (id: string) => apiPost(\`\${THING(id)}/start\`, { name: id, size: 1 });
export const dead = (id: string) => apiDelete(THING(id));
export const toggle = (id: string, verb: Verb) => apiPost(\`\${THING(id)}/\${verb}\`);
export const partial = (id: string) => apiPost(\`\${V1}/things/x\${id}\`);
export const free = (p: string) => apiPost(p);
export const edit = (id: string, body: { readonly label: string; readonly colour?: string }) =>
  apiPatch(THING(id), body);
export const viaRequest = (m: 'PUT' | 'DELETE') => request(m, \`\${V1}/gadgets?x=\${m}\`);
export const stray = () => fetch('/api/v1/elsewhere', { method: 'POST' });
`;

const LIVE = `
import { edit, free, live, partial, stray, toggle, viaRequest } from './api/things';
export function Live() {
  return <button onClick={() => {
    void live('a'); void toggle('a', 'open'); void partial('a'); void free('/v1/z');
    void edit('a', { label: 'x' }); void viaRequest('PUT'); void stray();
  }} />;
}
`;

const DEAD = `
import { dead } from './api/things';
export function Dead() { return <button onClick={() => void dead('a')} />; }
`;

function writeFixture(main: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'parity-fixture-'));
  fixtures.push(dir);
  const files: Record<string, string> = {
    'tsconfig.app.json': JSON.stringify({
      compilerOptions: {
        target: 'ES2022',
        lib: ['ES2022', 'DOM'],
        module: 'ESNext',
        moduleResolution: 'bundler',
        jsx: 'preserve',
        strict: true,
        noEmit: true,
        types: [],
      },
      include: ['src'],
    }),
    'src/api/client.ts': CLIENT,
    'src/api/things.ts': THINGS,
    'src/Live.tsx': LIVE,
    'src/Dead.tsx': DEAD,
    // A test imports the dead component: a test is not a caller.
    // A test may fetch directly: test source is not product source, so it is not reported.
    'src/Dead.test.tsx': `import { Dead } from './Dead';\nexport const x = <Dead />;\nvoid fetch('/x');\n`,
    'src/mount.ts': 'export const mount = (_node: unknown): void => {};\n',
    'src/main.tsx': main,
  };
  for (const [name, text] of Object.entries(files)) {
    fs.mkdirSync(path.dirname(path.join(dir, name)), { recursive: true });
    fs.writeFileSync(path.join(dir, name), text);
  }
  return dir;
}

const MOUNTED = `import { Live } from './Live';\nimport { mount } from './mount';\nmount(<Live />);\n`;
// `Live` is named only inside a type (`typeof Live`): a type reference is not a use.
const UNMOUNTED = `import { Live } from './Live';\nimport { mount } from './mount';\nmount(null as unknown as typeof Live);\n`;

const routes = (calls: readonly Call[]): string[] =>
  [...new Set(calls.map((c) => `${c.method} ${c.path}`))].sort();

describe('the committed UI call index', () => {
  it('is current (npm run parity:index)', () => {
    const result = spawnSync(process.execPath, [SCRIPT, '--check'], { encoding: 'utf8' });
    expect(result.stderr).toBe('');
    expect(result.status).toBe(0);
  }, 120_000);

  it('is written byte-identically by two runs, and sees the app', () => {
    const first = generate();
    expect(generate()).toBe(first);
    const index = JSON.parse(first) as Index;
    // FR-20, "the guard can see": a known mounted call and a known route.
    expect(index.calls.length).toBeGreaterThan(40);
    expect(routes(index.calls)).toContain('POST /api/v1/runs/define');
    expect(index.unresolved).toEqual([]);
  }, 120_000);
});

describe('the generator on a fixture tree', () => {
  it('counts mounted calls, expands unions and helpers, and reports what it cannot read', () => {
    const index = JSON.parse(generate(writeFixture(MOUNTED))) as Index;
    expect(routes(index.calls)).toEqual(
      [
        'DELETE /api/v1/gadgets',
        'PATCH /api/v1/things/{}',
        'POST /api/v1/things/{}/open',
        'POST /api/v1/things/{}/close',
        'POST /api/v1/things/{}/start',
        'PUT /api/v1/gadgets',
      ].sort(),
    );
    const start = index.calls.find((c) => c.path === '/api/v1/things/{}/start');
    expect(start?.body).toBe('resolved');
    expect(start?.body_keys).toEqual(['name', 'size']);
    expect(start?.chain?.[0]).toBe('src/main.tsx:3');
    expect(start?.chain).toContain('src/Live.tsx#Live');
    const patch = index.calls.find((c) => c.method === 'PATCH');
    expect(patch?.body_keys).toEqual(['colour', 'label']);
    // Defined, and imported only by a test: no call.
    expect(routes(index.defined_not_mounted)).toEqual(['DELETE /api/v1/things/{}']);
    const reasons = index.unresolved.map((u) => `${u.site} ${u.reason}`).join('\n');
    expect(reasons).toMatch(/things\.ts:9 apiPost: a value fills part of a segment/);
    expect(reasons).toMatch(/things\.ts:10 apiPost: path does not start with/);
    expect(reasons).toMatch(/things\.ts:14 network primitive fetch outside client\.ts/);
    expect(index.unresolved).toHaveLength(3);
  }, 120_000);

  it('drops every call of a component once its only JSX use is gone', () => {
    const index = JSON.parse(generate(writeFixture(UNMOUNTED))) as Index;
    expect(index.calls).toEqual([]);
    expect(routes(index.defined_not_mounted)).toContain('POST /api/v1/things/{}/start');
    // The stray fetch is reported whether or not it is mounted: it is source, not a call.
    expect(index.unresolved.map((u) => u.reason)).toEqual([
      'network primitive fetch outside client.ts',
    ]);
  }, 120_000);
});
