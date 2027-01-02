// The UI call index (ENH-014 PW0 FR-6, FR-7, FR-8; Q-A1 a, Q-A2 a, Q-A3 a, Q-A4 a).
//
// Static reachability from the entry module, with every network primitive accounted for:
//
// - A *unit* is one top-level declaration (a function, a class, one `const`) or one top-level
//   statement. The roots are every unit of the entry module (`src/main.tsx`, which the build names
//   in `index.html`) and every top-level statement that is not a declaration in a module the entry
//   loads through runtime imports. A unit is reachable when a reachable unit REFERENCES it (a call,
//   a JSX use, a hook or store read, a value passed along); a type reference does not count. A
//   module imported only by tests, stories or dead modules contributes nothing.
// - A *call* is a call of one of `src/api/client.ts`'s exported wrappers (`WRAPPERS`). Its method
//   and path are evaluated symbolically: string and template literals, `const`s, finite literal
//   unions (by type), conditionals (both branches), `+`, and calls of local path helpers (inlined,
//   their parameters bound to the arguments). A non-literal string or number is a path parameter
//   `{}` only when it fills a whole segment; anything else is UNRESOLVED, and the guard fails until
//   the code is reshaped (no annotations: Q-A3 a). The query string is dropped.
// - Every `fetch`, `XMLHttpRequest`, `EventSource` or `WebSocket` outside `client.ts` is
//   UNRESOLVED; every socket.io `emit` is listed with its event so the guard can join it to the
//   backend's live handlers.
//
// Output is deterministic (sorted, no timestamps): `frontend/parity/ui-call-index.json`.
//
//   node scripts/parity-index.mjs            print the index
//   node scripts/parity-index.mjs --write    write it
//   node scripts/parity-index.mjs --check    exit 1 unless the committed file is current
//   --root DIR                               index another tree (the generator's own tests)

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const FRONTEND = path.resolve(HERE, '..');
/** The frontend being indexed: `FRONTEND`, or a fixture tree (`--root`, the generator's own tests). */
let ROOT = FRONTEND;
const indexFile = () => path.join(ROOT, 'parity', 'ui-call-index.json');
const ENTRY = 'src/main.tsx';
const CLIENT = 'src/api/client.ts';
/** `client.ts`'s browser base (`API_BASE`), prefixed to every path. */
const API_BASE = '/api';

/** The client's wrappers: [method or null (from argument 0), path argument, body argument]. */
const WRAPPERS = {
  apiGet: ['GET', 0, null],
  apiPost: ['POST', 0, 1],
  apiPut: ['PUT', 0, 1],
  apiPatch: ['PATCH', 0, 1],
  apiDelete: ['DELETE', 0, null],
  request: [null, 1, 2],
  requestOrThrow: [null, 1, 2],
  requestRaw: [null, 1, 2],
};
const HTTP = new Set(['GET', 'POST', 'PUT', 'PATCH', 'DELETE']);
/** A dynamic value inside a path: one character no route contains. */
const DYN = '\u0000';
/** More alternatives than this is unresolved (a path built from an open-ended combination). */
const MAX_ALTERNATIVES = 64;

class Unresolved extends Error {}

function rel(file) {
  return path.relative(ROOT, file).split(path.sep).join('/');
}

function isProductSource(file) {
  const r = rel(file);
  if (!r.startsWith('src/') || r.endsWith('.d.ts')) return false;
  if (/\.(test|spec)\.(ts|tsx)$/.test(r)) return false;
  if (r.startsWith('src/test/') || r.startsWith('src/testing/')) return false;
  return /\.(ts|tsx)$/.test(r);
}

function makeProgram() {
  const configPath = path.join(ROOT, 'tsconfig.app.json');
  const read = ts.readConfigFile(configPath, ts.sys.readFile);
  if (read.error) throw new Error(ts.flattenDiagnosticMessageText(read.error.messageText, '\n'));
  const parsed = ts.parseJsonConfigFileContent(read.config, ts.sys, ROOT);
  const options = { ...parsed.options, noEmit: true, composite: false, incremental: false };
  delete options.tsBuildInfoFile;
  return ts.createProgram({ rootNames: parsed.fileNames, options });
}

function lineOf(node) {
  const sf = node.getSourceFile();
  return sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
}

function siteOf(node) {
  return `${rel(node.getSourceFile().fileName)}:${lineOf(node)}`;
}

// ----------------------------------------------------------------------------- units

function isDeclarationStatement(stmt) {
  return (
    ts.isFunctionDeclaration(stmt) ||
    ts.isClassDeclaration(stmt) ||
    ts.isVariableStatement(stmt) ||
    ts.isInterfaceDeclaration(stmt) ||
    ts.isTypeAliasDeclaration(stmt) ||
    ts.isEnumDeclaration(stmt) ||
    ts.isImportDeclaration(stmt) ||
    ts.isImportEqualsDeclaration(stmt) ||
    ts.isExportDeclaration(stmt) ||
    ts.isModuleDeclaration(stmt)
  );
}

/** The unit a node belongs to, or null (an import, a type, outside product source). */
function unitOf(node) {
  let n = node;
  while (n && n.parent && !ts.isSourceFile(n.parent)) {
    if (ts.isVariableDeclaration(n) && n.parent.parent && ts.isSourceFile(n.parent.parent.parent)) {
      return n;
    }
    n = n.parent;
  }
  if (!n || !n.parent) return null;
  if (!isProductSource(n.getSourceFile().fileName)) return null;
  if (ts.isVariableStatement(n)) return null; // reached only through a declaration above
  if (
    ts.isInterfaceDeclaration(n) ||
    ts.isTypeAliasDeclaration(n) ||
    ts.isImportDeclaration(n) ||
    ts.isExportDeclaration(n)
  ) {
    return null;
  }
  return n;
}

function unitKey(unit) {
  const file = rel(unit.getSourceFile().fileName);
  const name = unit.name && ts.isIdentifier(unit.name) ? unit.name.text : null;
  if (ts.isEnumDeclaration(unit) && name) return `${file}#${name}`;
  return name ? `${file}#${name}` : `${file}:${lineOf(unit)}`;
}

function insideType(node) {
  for (let n = node.parent; n; n = n.parent) {
    if (ts.isTypeNode(n) || ts.isTypeAliasDeclaration(n) || ts.isInterfaceDeclaration(n)) {
      return true;
    }
    if (ts.isHeritageClause(n) && n.token === ts.SyntaxKind.ImplementsKeyword) return true;
  }
  return false;
}

function resolveSymbol(checker, sym) {
  let s = sym;
  for (let i = 0; s && s.flags & ts.SymbolFlags.Alias && i < 16; i += 1) {
    s = checker.getAliasedSymbol(s);
  }
  return s;
}

function referencedUnits(checker, unit) {
  const out = new Map();
  const visit = (node) => {
    if (ts.isIdentifier(node) && !insideType(node)) {
      let sym = checker.getSymbolAtLocation(node);
      if (node.parent && ts.isShorthandPropertyAssignment(node.parent)) {
        sym = checker.getShorthandAssignmentValueSymbol(node.parent) ?? sym;
      }
      sym = resolveSymbol(checker, sym);
      for (const decl of sym?.declarations ?? []) {
        const target = unitOf(decl);
        if (target && target !== unit) out.set(unitKey(target), target);
      }
    }
    ts.forEachChild(node, visit);
  };
  ts.forEachChild(unit, visit);
  return out;
}

/** Runtime-imported modules of `sf` (type-only imports and re-exports do not load code). */
function runtimeImports(program, sf) {
  const out = [];
  const add = (spec) => {
    if (!spec || !ts.isStringLiteral(spec)) return;
    const resolved = ts.resolveModuleName(
      spec.text,
      sf.fileName,
      program.getCompilerOptions(),
      ts.sys,
    ).resolvedModule;
    if (resolved && !resolved.isExternalLibraryImport) {
      const target = program.getSourceFile(resolved.resolvedFileName);
      if (target) out.push(target);
    }
  };
  for (const stmt of sf.statements) {
    if (ts.isImportDeclaration(stmt)) {
      const clause = stmt.importClause;
      if (clause?.isTypeOnly) continue;
      const named = clause?.namedBindings;
      if (
        clause &&
        !clause.name &&
        named &&
        ts.isNamedImports(named) &&
        named.elements.length > 0 &&
        named.elements.every((e) => e.isTypeOnly)
      ) {
        continue;
      }
      add(stmt.moduleSpecifier);
    } else if (ts.isExportDeclaration(stmt) && !stmt.isTypeOnly) {
      add(stmt.moduleSpecifier);
    }
  }
  const dynamic = (node) => {
    if (ts.isCallExpression(node) && node.expression.kind === ts.SyntaxKind.ImportKeyword) {
      add(node.arguments[0]);
    }
    ts.forEachChild(node, dynamic);
  };
  ts.forEachChild(sf, dynamic);
  return out;
}

function reachability(program, checker) {
  const entry = program.getSourceFile(path.join(ROOT, ENTRY));
  if (!entry) throw new Error(`entry module ${ENTRY} is not in the program`);
  const loaded = new Set();
  const stack = [entry];
  while (stack.length) {
    const sf = stack.pop();
    if (loaded.has(sf.fileName) || !isProductSource(sf.fileName)) continue;
    loaded.add(sf.fileName);
    stack.push(...runtimeImports(program, sf));
  }
  const roots = new Map();
  for (const sf of program.getSourceFiles()) {
    if (!loaded.has(sf.fileName)) continue;
    const isEntry = sf === entry;
    for (const stmt of sf.statements) {
      if (ts.isVariableStatement(stmt)) {
        if (isEntry) for (const d of stmt.declarationList.declarations) roots.set(unitKey(d), d);
        continue;
      }
      if (isDeclarationStatement(stmt)) {
        if (isEntry && (ts.isFunctionDeclaration(stmt) || ts.isClassDeclaration(stmt))) {
          roots.set(unitKey(stmt), stmt);
        }
        continue;
      }
      roots.set(unitKey(stmt), stmt);
    }
  }
  // Breadth first, in sorted order, so each unit's chain is the same on every run.
  const parent = new Map();
  const units = new Map();
  let frontier = [...roots.keys()].sort();
  for (const key of frontier) {
    units.set(key, roots.get(key));
    parent.set(key, null);
  }
  while (frontier.length) {
    const next = [];
    for (const key of frontier) {
      const refs = referencedUnits(checker, units.get(key));
      for (const ref of [...refs.keys()].sort()) {
        if (parent.has(ref)) continue;
        parent.set(ref, key);
        units.set(ref, refs.get(ref));
        next.push(ref);
      }
    }
    frontier = next.sort();
  }
  const chain = (key) => {
    const out = [];
    for (let k = key; k !== null && k !== undefined; k = parent.get(k)) out.unshift(k);
    return out;
  };
  return { reachable: parent, chain, loaded };
}

// ----------------------------------------------------------------------------- evaluation

function cross(a, b) {
  const out = new Set();
  for (const x of a) for (const y of b) out.add(x + y);
  if (out.size > MAX_ALTERNATIVES) throw new Unresolved('too many alternatives');
  return out;
}

function literalsOfType(checker, type) {
  const parts = type.isUnion() ? type.types : [type];
  const out = new Set();
  for (const t of parts) {
    if (t.isStringLiteral()) out.add(t.value);
    else if (t.isNumberLiteral()) out.add(String(t.value));
    else return null;
  }
  return out.size > 0 && out.size <= MAX_ALTERNATIVES ? out : null;
}

function isStringish(type) {
  const parts = type.isUnion() ? type.types : [type];
  return parts.every(
    (t) =>
      t.flags &
      (ts.TypeFlags.String |
        ts.TypeFlags.Number |
        ts.TypeFlags.StringLiteral |
        ts.TypeFlags.NumberLiteral |
        ts.TypeFlags.TemplateLiteral),
  );
}

/** The single expression a helper function returns, or null. */
function returnedExpression(fn) {
  if (!fn.body) return null;
  if (!ts.isBlock(fn.body)) return fn.body;
  const returns = fn.body.statements.filter(ts.isReturnStatement);
  return fn.body.statements.length === 1 && returns.length === 1 ? returns[0].expression : null;
}

function functionOf(decl) {
  if (ts.isFunctionDeclaration(decl)) return decl;
  if (ts.isVariableDeclaration(decl) && decl.initializer) {
    const init = decl.initializer;
    if (ts.isArrowFunction(init) || ts.isFunctionExpression(init)) return init;
  }
  return null;
}

function evalString(checker, expr, env, depth = 0) {
  if (depth > 24) throw new Unresolved('evaluation too deep');
  const again = (e, en = env) => evalString(checker, e, en, depth + 1);
  if (
    ts.isParenthesizedExpression(expr) ||
    ts.isAsExpression(expr) ||
    ts.isNonNullExpression(expr)
  ) {
    return again(expr.expression);
  }
  if (ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr)) {
    return new Set([expr.text]);
  }
  if (ts.isNumericLiteral(expr)) return new Set([expr.text]);
  if (ts.isTemplateExpression(expr)) {
    let acc = new Set([expr.head.text]);
    for (const span of expr.templateSpans) {
      acc = cross(acc, again(span.expression));
      acc = cross(acc, new Set([span.literal.text]));
    }
    return acc;
  }
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    return cross(again(expr.left), again(expr.right));
  }
  if (ts.isConditionalExpression(expr)) {
    const out = new Set([...again(expr.whenTrue), ...again(expr.whenFalse)]);
    if (out.size > MAX_ALTERNATIVES) throw new Unresolved('too many alternatives');
    return out;
  }
  if (ts.isIdentifier(expr) && env.has(expr.text)) {
    const bound = env.get(expr.text);
    if (bound.kind === 'values') return bound.values;
    return again(bound.expr, bound.env);
  }
  if (ts.isCallExpression(expr)) {
    const callee = expr.expression;
    const name = ts.isIdentifier(callee) ? callee.text : null;
    if (name === 'encodeURIComponent' || name === 'encodeURI' || name === 'String') {
      const inner = expr.arguments[0];
      const literal = inner ? literalsOfType(checker, checker.getTypeAtLocation(inner)) : null;
      return literal ?? new Set([DYN]);
    }
    const sym = resolveSymbol(checker, checker.getSymbolAtLocation(callee));
    const decl = sym?.declarations?.[0];
    const fn = decl ? functionOf(decl) : null;
    const body = fn ? returnedExpression(fn) : null;
    if (fn && body && isProductSource(decl.getSourceFile().fileName)) {
      const inner = new Map();
      fn.parameters.forEach((p, i) => {
        if (!ts.isIdentifier(p.name)) return;
        const arg = expr.arguments[i];
        inner.set(
          p.name.text,
          arg
            ? { kind: 'expr', expr: arg, env }
            : p.initializer
              ? { kind: 'expr', expr: p.initializer, env }
              : { kind: 'values', values: new Set(['']) },
        );
      });
      return again(body, inner);
    }
  }
  if (ts.isIdentifier(expr) || ts.isPropertyAccessExpression(expr)) {
    const sym = resolveSymbol(
      checker,
      checker.getSymbolAtLocation(ts.isIdentifier(expr) ? expr : expr.name),
    );
    const decl = sym?.declarations?.[0];
    if (
      decl &&
      ts.isVariableDeclaration(decl) &&
      decl.initializer &&
      decl.parent.flags & ts.NodeFlags.Const
    ) {
      return again(decl.initializer, new Map());
    }
    if (decl && ts.isPropertyAssignment(decl)) return again(decl.initializer, new Map());
  }
  const type = checker.getTypeAtLocation(expr);
  const literal = literalsOfType(checker, type);
  if (literal) return literal;
  if (isStringish(type)) return new Set([DYN]);
  throw new Unresolved(`cannot evaluate ${expr.getText().slice(0, 80)}`);
}

/** A concrete path (with DYN) as a normalised route path, or throws Unresolved. */
function normalisePath(raw) {
  const noQuery = raw.split('?', 1)[0].split('#', 1)[0];
  if (!noQuery.startsWith('/')) throw new Unresolved(`path does not start with "/": ${noQuery}`);
  const segments = noQuery
    .slice(1)
    .split('/')
    .map((seg) => {
      if (seg === DYN) return '{}';
      if (seg.includes(DYN)) throw new Unresolved(`a value fills part of a segment: ${seg}`);
      return seg;
    });
  return `${API_BASE}/${segments.join('/')}`.replace(/\/+$/, '') || '/';
}

function objectKeys(checker, expr, depth = 0) {
  if (depth > 12) return null;
  if (ts.isParenthesizedExpression(expr) || ts.isAsExpression(expr)) {
    return objectKeys(checker, expr.expression, depth + 1);
  }
  if (ts.isConditionalExpression(expr)) {
    const a = objectKeys(checker, expr.whenTrue, depth + 1);
    const b = objectKeys(checker, expr.whenFalse, depth + 1);
    return a && b ? new Set([...a, ...b]) : null;
  }
  if (ts.isObjectLiteralExpression(expr)) {
    const keys = new Set();
    for (const prop of expr.properties) {
      if (ts.isSpreadAssignment(prop)) {
        const inner = objectKeys(checker, prop.expression, depth + 1);
        if (!inner) return null;
        for (const k of inner) keys.add(k);
      } else if (prop.name && (ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name))) {
        keys.add(prop.name.text);
      } else {
        return null;
      }
    }
    return keys;
  }
  const type = checker.getTypeAtLocation(expr);
  if (type.flags & (ts.TypeFlags.Any | ts.TypeFlags.Unknown)) return null;
  if (checker.getIndexInfosOfType(type).length > 0) return null;
  const parts = type.isUnion() ? type.types : [type];
  const keys = new Set();
  for (const t of parts) {
    if (t.flags & (ts.TypeFlags.Undefined | ts.TypeFlags.Null)) continue;
    if (!(t.flags & ts.TypeFlags.Object)) return null;
    if (checker.getIndexInfosOfType(t).length > 0) return null;
    for (const p of checker.getPropertiesOfType(t)) keys.add(p.getName());
  }
  return keys;
}

// ----------------------------------------------------------------------------- the index

function wrapperOf(checker, call) {
  const sym = resolveSymbol(checker, checker.getSymbolAtLocation(call.expression));
  const decl = sym?.declarations?.[0];
  if (!decl || rel(decl.getSourceFile().fileName) !== CLIENT) return null;
  const name = sym.getName();
  return Object.hasOwn(WRAPPERS, name) ? [name, WRAPPERS[name]] : null;
}

function enclosingFunctionUnit(node) {
  return unitOf(node);
}

export function buildIndex(root = FRONTEND) {
  ROOT = path.resolve(root);
  const program = makeProgram();
  const checker = program.getTypeChecker();
  const { reachable, chain } = reachability(program, checker);
  const calls = [];
  const notMounted = [];
  const unresolved = [];
  const emits = [];
  for (const sf of program.getSourceFiles()) {
    if (!isProductSource(sf.fileName)) continue;
    const file = rel(sf.fileName);
    const visit = (node) => {
      if (ts.isCallExpression(node) || ts.isNewExpression(node)) {
        const callee = node.expression;
        const calleeName = ts.isIdentifier(callee)
          ? callee.text
          : ts.isPropertyAccessExpression(callee)
            ? callee.name.text
            : null;
        const unit = enclosingFunctionUnit(node);
        const key = unit ? unitKey(unit) : null;
        const mounted = key !== null && reachable.has(key);
        if (ts.isNewExpression(node)) {
          if (['XMLHttpRequest', 'EventSource', 'WebSocket'].includes(calleeName ?? '')) {
            unresolved.push({ site: siteOf(node), reason: `network primitive new ${calleeName}` });
          }
        } else if (ts.isIdentifier(callee) && callee.text === 'fetch' && file !== CLIENT) {
          unresolved.push({
            site: siteOf(node),
            reason: 'network primitive fetch outside client.ts',
          });
        } else if (ts.isPropertyAccessExpression(callee) && callee.name.text === 'emit') {
          const arg = node.arguments[0];
          emits.push({
            event: arg && ts.isStringLiteral(arg) ? arg.text : null,
            mounted,
            site: siteOf(node),
          });
          if (!(arg && ts.isStringLiteral(arg))) {
            unresolved.push({ site: siteOf(node), reason: 'socket emit with a computed event' });
          }
        } else if (file !== CLIENT) {
          const wrapper = wrapperOf(checker, node);
          if (wrapper) {
            const [name, [fixedMethod, pathArg, bodyArg]] = wrapper;
            let methods;
            let paths;
            try {
              if (fixedMethod) methods = new Set([fixedMethod]);
              else {
                const m = node.arguments[0];
                if (!m) throw new Unresolved('no method argument');
                methods = evalString(checker, m, new Map());
                for (const x of methods) if (!HTTP.has(x)) throw new Unresolved(`method ${x}`);
              }
              const p = node.arguments[pathArg];
              if (!p) throw new Unresolved('no path argument');
              paths = new Set([...evalString(checker, p, new Map())].map(normalisePath));
            } catch (err) {
              if (!(err instanceof Unresolved)) throw err;
              if (mounted)
                unresolved.push({ site: siteOf(node), reason: `${name}: ${err.message}` });
              ts.forEachChild(node, visit);
              return;
            }
            let bodyKeys = [];
            let body = 'none';
            if (bodyArg !== null && node.arguments[bodyArg]) {
              const keys = objectKeys(checker, node.arguments[bodyArg]);
              body = keys ? 'resolved' : 'unresolved';
              bodyKeys = keys ? [...keys].sort() : [];
            }
            for (const method of [...methods].sort()) {
              for (const p of [...paths].sort()) {
                const entry = { method, path: p, body, body_keys: bodyKeys, site: siteOf(node) };
                if (mounted) calls.push({ ...entry, chain: chain(key) });
                else notMounted.push(entry);
              }
            }
          }
        }
      }
      ts.forEachChild(node, visit);
    };
    ts.forEachChild(sf, visit);
  }
  const bySite = (a, b) =>
    a.method === b.method && a.path === b.path
      ? a.site.localeCompare(b.site, 'en', { numeric: true })
      : `${a.path} ${a.method}`.localeCompare(`${b.path} ${b.method}`);
  calls.sort(bySite);
  notMounted.sort(bySite);
  unresolved.sort((a, b) => a.site.localeCompare(b.site, 'en', { numeric: true }));
  emits.sort((a, b) => a.site.localeCompare(b.site, 'en', { numeric: true }));
  return {
    about:
      'Generated by frontend/scripts/parity-index.mjs (ENH-014 PW0 FR-6). Do not edit: run `npm run parity:index`.',
    entry: ENTRY,
    client: CLIENT,
    calls,
    defined_not_mounted: notMounted,
    socket_emits: emits,
    unresolved,
  };
}

export function renderIndex(index) {
  return `${JSON.stringify(index, null, 2)}\n`;
}

const invoked = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invoked) {
  const args = process.argv.slice(2);
  const at = args.indexOf('--root');
  const root = at >= 0 ? args[at + 1] : FRONTEND;
  const text = renderIndex(buildIndex(root));
  const file = indexFile();
  if (args.includes('--write')) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, text);
    process.stdout.write(`wrote ${rel(file)}\n`);
  } else if (args.includes('--check')) {
    const committed = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
    if (committed !== text) {
      process.stderr.write(
        `${rel(file)} is stale: run \`npm run parity:index\` and commit the result.\n`,
      );
      process.exit(1);
    }
    process.stdout.write(`${rel(file)} is current\n`);
  } else {
    process.stdout.write(text);
  }
}
