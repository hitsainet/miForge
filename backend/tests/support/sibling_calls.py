"""Every HTTP call ``clients/`` makes to a sibling, read by AST, and the declared inventory
(024 FR-024.11, FR-024.12; FTDD §6.4).

**An inventory, not a search.** A regex over source that matches nothing asserts nothing
(suite memory ``source-scrape-guards-fail-open``). So the guards compare the call sites found
here with :data:`DECLARED` **in both directions**: a new call nobody declared is red, and so is
a declared call the walk no longer finds, which is what a changed layout or a renamed receiver
looks like. Each module that imports ``httpx`` must also yield at least one site.

A call site is ``(module, method, path)``:

* a verb on an HTTP client (``client.get(…)``, ``self._client.post(…)``,
  ``client.stream("GET", …)``, ``self._client.request(…)``) or on ``httpx`` itself, or
  miDataworks' ``self._request(method, path, …)`` dispatcher;
* the path resolved from a string, an f-string (each formatted value reads ``{}``), a module
  constant, or a single assignment in the enclosing function; anything else reads
  ``<dynamic>``, which must be declared like any other site.

The JSON body's keys are read when the body is a dict literal (``json=`` / ``json_body=``);
otherwise they are unknown and the inventory is what forces a review.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
CLIENTS = SRC / "clients"
DYNAMIC = "<dynamic>"

_VERBS = {"get": "GET", "post": "POST", "put": "PUT", "patch": "PATCH", "delete": "DELETE"}
_GENERIC = {"request", "stream"}


@dataclass(frozen=True)
class Site:
    module: str
    method: str
    path: str
    line: int
    body_keys: tuple[str, ...] | None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.module, self.method, self.path)


#: Every sibling call ``clients/`` makes today, and why it is allowed. Sibling: the app the
#: module's base URL names. **Add a row only for a read, or for a request that changes nothing
#: in the sibling's lens or weights state**; feature 026 adds its gate and record reads, 027
#: its export reads, and 024-2 miServer's J-Lens status read (FR-024.8).
DECLARED: dict[tuple[str, str, str], str] = {
    # The configured activation source (ADR-010, scoring): a statistics computation over a
    # payload; the route comes from configuration, so its path is dynamic.
    ("activations", "POST", DYNAMIC): "activation statistics (scoring), a computation",
    # Feature 027: a read of the exported J-Lens hand-off and the lens file it names, once per
    # run, to pin a watchlist. It reads; it never clears, marks or loads anything.
    ("activations", "GET", DYNAMIC): "the J-Lens hand-off and lens (watchlist pin), a read",
    # miDataworks (F3, F7): the review-queue exchange and the export reads.
    ("midataworks", DYNAMIC, DYNAMIC): "the _request dispatcher every call below goes through",
    ("midataworks", "POST", "/api/v1/review-queues"): "open a review queue",
    ("midataworks", "GET", "/api/v1/review-queues/{}"): "read a review queue",
    ("midataworks", "POST", "/api/v1/review-queues/{}/close"): "close a review queue",
    ("midataworks", "POST", "/api/v1/review-queues/{}/candidates"): "add review candidates",
    ("midataworks", "GET", "/api/v1/review-queues/{}/decisions"): "read review decisions",
    ("midataworks", "GET", "/api/v1/exports"): "list exports",
    ("midataworks", "GET", "/api/v1/exports/{}"): "read an export",
    ("midataworks", "GET", "/api/v1/exports/{}/files/{}"): "read an export file",
    ("midataworks", "GET", "/api/health"): "reachability",
    # miWorkbench (feature 016, WSP): the bundle reads and the scoring computation.
    ("miworkbench", "GET", "/api/v1/wsp/bundles/{}/sensitivity"): "read a bundle's sensitivity",
    ("miworkbench", "GET", "/api/v1/wsp/bundles/{}"): "read a bundle manifest",
    ("miworkbench", "GET", "/api/v1/wsp/bundles/{}/summary"): "read a bundle's sha and status",
    ("miworkbench", "GET", "/api/v1/wsp/bundles/{}/files/{}"): "read a bundle file",
    ("miworkbench", "POST", "/api/v1/wsp/score"): "score a candidate, a computation",
    # miServer (024 FR-024.8, ADR-030): the J-Lens status, for jlens_impact. A read.
    ("miserver", "GET", "/api/jlens/status"): "read the armed watchlists and active profiles",
    # Feature 026 (FR-026.4, FTASKS 2.4): one served profile, read for a fold. A read.
    ("miserver", "GET", "/api/jlens/profiles/{}"): "read one J-Lens profile for a fold plan",
    # Feature 026 (FR-026.1-.3): `_get`, the GET every gate, record and lens-document read goes
    # through (`read_jlens_gate`, `read_intervention_records`, `read_lens_document`,
    # `read_lens_publications` (F7: the lens's Hub location, by digest)). Reads.
    ("miworkbench", "GET", DYNAMIC): "the gate, intervention-record and lens-document reads",
}

#: Modules that import ``httpx`` and make no call, and why (each is checked to stay call-free).
TYPE_ONLY: dict[str, str] = {
    "midataworks_review": (
        "imports httpx for the transport annotation; its calls go through midataworks"
    ),
}

#: The lens reads miForge may make, by (module, method, path). Never a write (FR-024.11).
LENS_READS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("miserver", "GET", "/api/jlens/status"),  # 024 FR-024.8
        ("miserver", "GET", "/api/jlens/profiles/{}"),  # 026 FR-026.4
    }
)


def _constants(tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            out[target.id] = value.value
    return out


def _render(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            else:
                parts.append("{}")
        return "".join(parts)
    return None


def _resolve(node: ast.AST, constants: dict[str, str], function: ast.AST | None) -> str:
    rendered = _render(node)
    if rendered is not None:
        return rendered
    if isinstance(node, ast.Name):
        if function is not None:
            values = [
                sub.value
                for sub in ast.walk(function)
                if isinstance(sub, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == node.id for t in sub.targets)
            ]
            if len(values) == 1:
                local = _render(values[0])
                if local is not None:
                    return local
            if values:
                return DYNAMIC
        if node.id in constants:
            return constants[node.id]
    return DYNAMIC


def _body_keys(call: ast.Call) -> tuple[str, ...] | None:
    for keyword in call.keywords:
        if keyword.arg in ("json", "json_body", "data") and isinstance(keyword.value, ast.Dict):
            keys = [k.value for k in keyword.value.keys if isinstance(k, ast.Constant)]
            return tuple(str(k) for k in keys)
    return None


def _is_client(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in ("client", "httpx")
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == "_client"
    )


def _site(call: ast.Call, module: str, constants: dict[str, str], function: ast.AST | None):
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    dispatcher = (
        func.attr == "_request" and isinstance(func.value, ast.Name) and func.value.id == "self"
    )
    if not dispatcher and not _is_client(func.value):
        return None
    args = call.args
    if func.attr in _VERBS and args:
        method, path = _VERBS[func.attr], _resolve(args[0], constants, function)
    elif (func.attr in _GENERIC or dispatcher) and len(args) >= 2:
        method = _render(args[0]) or DYNAMIC
        path = _resolve(args[1], constants, function)
    else:
        return None
    method = method if method == DYNAMIC else method.upper()
    return Site(module, method, path, call.lineno, _body_keys(call))


def _walk(
    node: ast.AST, function: ast.AST | None, module: str, constants: dict[str, str]
) -> list[Site]:
    out: list[Site] = []
    for child in ast.iter_child_nodes(node):
        scope = child if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) else function
        if isinstance(child, ast.Call):
            site = _site(child, module, constants, function)
            if site is not None:
                out.append(site)
        out.extend(_walk(child, scope, module, constants))
    return out


def sites(directory: Path = CLIENTS) -> list[Site]:
    """Every sibling call site under ``directory``, in file and line order."""
    found: list[Site] = []
    for path in sorted(directory.glob("*.py")):
        tree = ast.parse(path.read_text("utf-8"))
        constants = _constants(tree)
        module = path.stem

        found.extend(_walk(tree, None, module, constants))
    return found


def http_modules(directory: Path = CLIENTS) -> list[str]:
    """The modules under ``directory`` that import ``httpx``: each must yield a call site."""
    out = []
    for path in sorted(directory.glob("*.py")):
        tree = ast.parse(path.read_text("utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(name == "httpx" or name.startswith("httpx.") for name in names):
                out.append(path.stem)
                break
    return out


#: A write-shaped call anywhere under ``backend/src``: ``<x>.post/put/patch/delete(path, …)``, or
#: ``<x>.request/stream(method, path, …)`` whose method is not a literal ``GET``.
_WRITES = {"post": "POST", "put": "PUT", "patch": "PATCH", "delete": "DELETE"}


def write_calls(directory: Path = SRC) -> list[Site]:
    """Every write-shaped call under ``directory`` (all of ``backend/src`` by default), on any
    receiver, its path resolved as :func:`sites` resolves one (``<dynamic>`` otherwise).

    The inventory above covers ``clients/``, ADR-010's one home for sibling calls; this is the
    wider net for a sibling write placed anywhere else (``services/``, a task, a tool), which the
    024 review planted in ``services/approval_gates.py`` and nothing caught (G1, G2). It reads the
    path only, so it cannot tell a sibling from miForge's own API: it is for words no miForge
    write route uses (a lens, a weights-change notice)."""
    found: list[Site] = []

    def visit(
        node: ast.AST, function: ast.AST | None, module: str, constants: dict[str, str]
    ) -> None:
        for child in ast.iter_child_nodes(node):
            scope = child if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) else function
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.args:
                attr, args = child.func.attr, child.args
                if attr in _WRITES:
                    found.append(
                        Site(
                            module,
                            _WRITES[attr],
                            _resolve(args[0], constants, function),
                            child.lineno,
                            _body_keys(child),
                        )
                    )
                elif attr in _GENERIC and len(args) >= 2:
                    method = (_render(args[0]) or DYNAMIC).upper()
                    if method != "GET":
                        found.append(
                            Site(
                                module,
                                method,
                                _resolve(args[1], constants, function),
                                child.lineno,
                                _body_keys(child),
                            )
                        )
            visit(child, scope, module, constants)

    for path in sorted(directory.rglob("*.py")):
        tree = ast.parse(path.read_text("utf-8"))
        visit(tree, None, path.relative_to(directory).as_posix(), _constants(tree))
    return found
