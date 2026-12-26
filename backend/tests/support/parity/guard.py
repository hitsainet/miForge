"""The UI/MCP parity guard's computation (ENH-014 PW0 FR-1 to FR-10, FR-16, FR-19, FR-20, FR-24).

For every write route the LIVE app serves (``app.openapi()``, never ``app.routes``), and for every
top-level request-body property of a PATCH or PUT route, each SIDE is present, or an exemption
(``records.EXEMPTIONS``) or a baseline row (``baseline.json``) covers it:

- **ui**: a call in the generated index ``frontend/parity/ui-call-index.json`` whose method and
  normalised path reach the route, from a component mounted from ``src/main.tsx``. A field is
  present when a mounted call's resolved body keys include it.
- **mcp**: a tool on the server built with the DEPLOYED categories (``gitops/pilot/mcp.yaml``
  ``MCP_TOOL_CATEGORIES``; D11, D15c) whose ledger call reaches the route
  (:func:`_tool_calls`). A field is present when that call's recorded ``json_body`` has the key.

Failures are kept apart (FR-9): ``gap`` (a side missing, nothing covers it), ``contradiction`` (a
record or row for a side that is present), ``stale`` (a record or row for a route or field that
is not served), plus ``unknown_ui_call`` (FR-8), ``unresolved`` (FR-6) and ``contract`` (FR-1).
Each message names the fixes (FR-24). miAssist is never an input (FR-5, D15b).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from tests.support.mcp_ledger import (
    full,
    ledger_calls,
    ledger_tools,
    normalise,
    template_matches,
)
from tests.support.parity.records import EXEMPTIONS, SIDES, Exemption

REPO = Path(__file__).resolve().parents[4]
INDEX = REPO / "frontend" / "parity" / "ui-call-index.json"
CONTRACT = REPO / "docs" / "schemas" / "miforge-answers-v1.json"
MANIFEST = REPO / "gitops" / "pilot" / "mcp.yaml"
BASELINE = Path(__file__).resolve().parent / "baseline.json"
ORIGIN = Path(__file__).resolve().parent / "baseline_origin.json"
PADR = REPO / "0xcc" / "adrs" / "000_PADR|miForge.md"
#: Every file the guard reads (FR-5: none is a miAssist path).
INPUTS = (INDEX, CONTRACT, MANIFEST, BASELINE, ORIGIN)

WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
#: Where a record's route may live: the REST API, and ENH-015's root and internal routes.
WRITE_PREFIXES = ("/api/", "/register", "/token", "/revoke", "/internal/mcp-auth/")
HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})
FIELD_METHODS = frozenset({"PUT", "PATCH"})
WAVES = ("PW1", "PW2", "PW3a", "PW3b", "PW3c", "PW4")

Entry = tuple[str, str, str | None, str]  # (METHOD, normalised path, field or None, side)

FIXES = (
    "fix: (1) add the missing side (a mounted UI call, regenerated with `npm run parity:index`, or "
    "a tool on a deployed category with its mcp_ledger.py row); (2) add a code-backed exemption in "
    "backend/tests/support/parity/records.py; (3) in PW0 only, a reconciled baseline row."
)


# ----------------------------------------------------------------------------- the routes


@cache
def served() -> dict[tuple[str, str], dict[str, Any]]:
    """``{(METHOD, normalised): {"template", "operation"}}`` of every route the live app serves."""
    from api.app import create_app

    doc = create_app().openapi()
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for template, operations in doc["paths"].items():
        for method, operation in operations.items():
            if method in HTTP_METHODS:
                out[(method.upper(), normalise(template))] = {
                    "template": template,
                    "operation": operation,
                    "components": doc.get("components", {}),
                }
    return out


def write_routes() -> set[tuple[str, str]]:
    return {key for key in served() if key[0] in WRITE_METHODS}


def contract_write_routes() -> set[tuple[str, str]]:
    """The write-route keys of the committed answers contract, ``responses`` and ``excluded``."""
    contract = json.loads(CONTRACT.read_text("utf-8"))
    keys = [*contract["responses"], *contract["excluded"]]
    out = set()
    for key in keys:
        method, path = key.split(" ", 1)
        if method in WRITE_METHODS:
            out.add((method, normalise(path)))
    return out


def route_for(method: str, concrete: str) -> tuple[str, str] | None:
    """The served route a call ``(method, concrete path)`` reaches: an exact normalised match, else
    the matching template with the fewest parameters (a literal segment wins)."""
    key = (method, normalise(concrete))
    if key in served():
        return key
    matches = [
        k
        for k, route in served().items()
        if k[0] == method and template_matches(route["template"], concrete)
    ]
    return min(matches, key=lambda k: (k[1].count("{}"), k[1]), default=None)


def fields_of(route: tuple[str, str]) -> set[str]:
    """The top-level properties of a PATCH or PUT route's JSON request body (Q-D1 a)."""
    entry = served().get(route)
    if route[0] not in FIELD_METHODS or entry is None:
        return set()
    content = entry["operation"].get("requestBody", {}).get("content", {})
    schema = content.get("application/json", {}).get("schema", {})
    for _ in range(8):
        if "$ref" not in schema:
            break
        schema = entry["components"]["schemas"][schema["$ref"].rsplit("/", 1)[-1]]
    return set(schema.get("properties", {}))


# ----------------------------------------------------------------------------- the MCP side


def deployed_categories() -> str:
    """``MCP_TOOL_CATEGORIES`` of the deployed MCP Deployment (``gitops/pilot/mcp.yaml``)."""
    import yaml

    docs = [doc for doc in yaml.safe_load_all(MANIFEST.read_text("utf-8")) if doc]
    (deployment,) = [d for d in docs if d.get("kind") == "Deployment"]
    (container,) = deployment["spec"]["template"]["spec"]["containers"]
    env = {e["name"]: e for e in container["env"]}
    return str(env["MCP_TOOL_CATEGORIES"]["value"])


@cache
def deployed_tools() -> frozenset[str]:
    """The tools the server registers with the deployed categories (D11, D15c; FR-4)."""
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    settings = MCPSettings(auth_token="parity-guard" * 3, tool_categories=deployed_categories())
    mcp, _ = build_server(settings)
    return frozenset(t.name for t in asyncio.run(mcp.list_tools()))


def _tool_calls() -> dict[str, list[tuple[str, str, dict[str, Any]]]]:
    """Every tool's recorded calls ``[(METHOD, path under /api/v1, payload)]`` from the ledger:
    an ``EXPECTED_CALLS`` row, or every call of a tool's ``EXPECTED_SEQUENCES`` rows (ENH-014
    PW4's ``forge_wsp_patch``). THE one place the guard reads the ledger."""
    return {
        tool: [(method, path, dict(payload)) for method, path, payload in ledger_calls(tool)]
        for tool in sorted(ledger_tools())
    }


#: Q-D2 (a): more recorded calls of a REAL tool, one per optional key a PATCH or PUT body can
#: carry, where the ledger's one sample does not send it. Each is run through the caller harness
#: (the tool's own argument validation and code) and only the keys it actually sends count.
FIELD_EVIDENCE: dict[str, tuple[dict[str, Any], ...]] = {
    # The step's answers pass through as the body; one call per step shape (steps 1, 2, skip).
    "forge_commit_draft_step": (
        {
            "draft_id": "draft-1",
            "number": 1,
            "answers": {"name": "legal", "version": 1, "domain": "legal", "domain_given": True},
        },
        {"draft_id": "draft-1", "number": 2, "answers": {"slots": {}}},
        {"draft_id": "draft-1", "number": 6, "answers": {"skip": True}},
    ),
}


@cache
def recorded_field_calls() -> tuple[tuple[str, str, str, frozenset[str]], ...]:
    """``(tool, METHOD, path, json_body keys)`` of every :data:`FIELD_EVIDENCE` call, recorded."""
    from tests.support.mcp_harness import build_harness, call_tool

    out = []
    for tool, argument_sets in sorted(FIELD_EVIDENCE.items()):
        for arguments in argument_sets:
            mcp, client = build_harness()
            call_tool(mcp, tool, arguments, check=False)
            for method, path, kwargs in client.calls:
                body = kwargs.get("json_body")
                keys = frozenset(body) if isinstance(body, dict) else frozenset()
                out.append((tool, method, path, keys))
    return tuple(out)


def mcp_coverage(
    tools: Iterable[str] | None = None,
) -> dict[tuple[str, str], dict[str, set[str]]]:
    """``{route: {tool: json_body keys}}`` for every deployed tool's calls (the ledger's, and the
    recorded :data:`FIELD_EVIDENCE` calls for fields)."""
    deployed = set(deployed_tools() if tools is None else tools)
    out: dict[tuple[str, str], dict[str, set[str]]] = {}
    for tool, calls in _tool_calls().items():
        if tool not in deployed:
            continue
        for method, path, payload in calls:
            route = route_for(method, full(path.split("?", 1)[0]))
            if route is None:
                continue
            body = payload.get("json_body")
            keys = set(body) if isinstance(body, dict) else set()
            out.setdefault(route, {}).setdefault(tool, set()).update(keys)
    for tool, method, path, keys in recorded_field_calls():
        route = route_for(method, full(path.split("?", 1)[0]))
        if tool in deployed and route is not None and tool in out.get(route, {}):
            out[route][tool].update(keys)
    return out


# ----------------------------------------------------------------------------- socket emits


def socket_handlers() -> set[str]:
    """The events the live socket.io server handles (``api.sockets.sio``), its default namespace."""
    from api.sockets import sio

    return set(sio.handlers.get("/", {}))


def unhandled_emits(index: dict[str, Any]) -> set[str]:
    """Events a MOUNTED UI emit sends that the backend does not handle (FR-6's socket half)."""
    handled = socket_handlers()
    return {
        e["event"]
        for e in index.get("socket_emits", [])
        if e.get("mounted") and e.get("event") is not None and e["event"] not in handled
    }


# ----------------------------------------------------------------------------- the UI side


def ui_index(path: Path = INDEX) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return data


def ui_coverage(
    index: dict[str, Any],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], list[str]]:
    """``({route: [calls]}, [unknown-call messages])`` from the index's mounted calls (FR-8)."""
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    unknown: list[str] = []
    for call in index["calls"]:
        route = route_for(call["method"], call["path"])
        if route is None:
            unknown.append(
                f"unknown_ui_call: {call['method']} {call['path']} at {call['site']} reaches no "
                "route the app serves (wrong method or path). fix: correct the call, then "
                "`npm run parity:index`."
            )
            continue
        out.setdefault(route, []).append(call)
    return out, unknown


# ----------------------------------------------------------------------------- the baseline


@dataclass(frozen=True)
class Row:
    method: str
    path: str
    field: str | None
    side: str
    wave: str
    source: str

    @property
    def entry(self) -> Entry:
        return (self.method, self.path, self.field, self.side)

    def as_list(self) -> list[Any]:
        return [self.method, self.path, self.field, self.side, self.wave, self.source]


def read_rows(text: str) -> list[Row]:
    data = json.loads(text)
    return [Row(*row) for row in data["rows"]]


def baseline_rows(path: Path = BASELINE) -> list[Row]:
    return read_rows(path.read_text("utf-8"))


def render_rows(rows: Iterable[Row], about: str) -> str:
    ordered = sorted(rows, key=lambda r: (r.path, r.method, r.field or "", r.side))
    body = {"about": about, "rows": [r.as_list() for r in ordered]}
    return json.dumps(body, indent=1, ensure_ascii=False) + "\n"


# ----------------------------------------------------------------------------- the report


@dataclass
class Report:
    gaps: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    unknown_ui_calls: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    records: list[str] = field(default_factory=list)
    #: entries still missing a side, whatever covers them (for the baseline script)
    missing: set[Entry] = field(default_factory=set)
    present: set[Entry] = field(default_factory=set)

    def failures(self) -> list[str]:
        return [
            *self.records,
            *self.unresolved,
            *self.unknown_ui_calls,
            *self.stale,
            *self.contradictions,
            *self.gaps,
        ]


def check_records(records: Iterable[Exemption]) -> list[str]:
    """FR-11: every field valid, and a backing for the kind (a reason alone is never enough)."""
    from tests.support.parity.records import KINDS

    out = []
    for r in records:
        where = f"{r.method} {r.path} field={r.field} side={r.side}"
        # ENH-015 (feature 023): the MCP authorization server's protocol routes are served at the
        # root and the MCP pod's at /internal (P0 §4), not under /api.
        if r.method not in WRITE_METHODS or not r.path.startswith(WRITE_PREFIXES):
            out.append(f"record: {where}: method and path must name a write route")
        if r.side not in SIDES:
            out.append(f"record: {where}: side must be one of {SIDES}")
        if r.kind not in KINDS:
            out.append(f"record: {where}: kind {r.kind!r} is not one of {KINDS}")
        if not r.source or not str(r.source).strip():
            out.append(f"record: {where}: no source (a sweep row, a BRD decision or a dated id)")
        if not r.reason or len(r.reason.strip()) < 20:
            out.append(f"record: {where}: the reason is missing or too short")
        backing = dict(r.backing or {})
        need = {
            "OPERATOR_ONLY": {"code", "service", "body", "path_values"},
            "INTERNAL": {"repo", "module", "function", "called_from"},
            "COVERED": {"twin", "service"},
            "DECISION": {"decision"},
        }.get(r.kind, set())
        missing = sorted(need - set(backing))
        if not backing or missing:
            out.append(
                f"record: {where}: kind {r.kind} needs backing {sorted(need)}; missing {missing} "
                "(a reason alone is not an exemption, BR-1)"
            )
        if r.kind == "COVERED" and not missing:
            out.extend(_covered_problems(where, backing))
    seen: set[Entry] = set()
    for r in records:
        if r.entry in seen:
            out.append(f"record: {r.entry} is exempted twice")
        seen.add(r.entry)
    return out


def _covered_problems(where: str, backing: dict[str, Any]) -> list[str]:
    """PW0 FR-14 (ENH014-PW4-G2G3): a ``COVERED`` record names its twin routes and the service
    function both must reach, as ``module:function`` that resolves. The behaviour (each route
    calls it exactly once) is proven by ``tests/integration/parity/test_covered_driven.py``;
    that each twin has the record's side is checked in :func:`compute`."""
    import importlib

    out = []
    twins = backing.get("twin")
    if not isinstance(twins, (list, tuple)) or not twins:
        return [f"record: {where}: COVERED twin must be a non-empty list of (method, path)"]
    for twin in twins:
        if (
            not isinstance(twin, (list, tuple))
            or len(twin) != 2
            or twin[0] not in WRITE_METHODS
            or not str(twin[1]).startswith("/api/")
        ):
            out.append(f"record: {where}: COVERED twin {twin!r} is not a write route")
    service = backing.get("service")
    module, _, name = str(service).partition(":")
    try:
        target = getattr(importlib.import_module(module), name) if name else None
    except (ImportError, AttributeError):
        target = None
    if not callable(target):
        out.append(f"record: {where}: COVERED service {service!r} does not resolve to a function")
    return out


def compute(
    *,
    index: dict[str, Any] | None = None,
    records: Iterable[Exemption] = EXEMPTIONS,
    rows: Iterable[Row] | None = None,
    tools: Iterable[str] | None = None,
    routes: set[tuple[str, str]] | None = None,
) -> Report:
    """The two-side rule over every write route and field (FR-9, FR-10)."""
    report = Report()
    index = ui_index() if index is None else index
    records = list(records)
    rows = baseline_rows() if rows is None else list(rows)
    routes = write_routes() if routes is None else routes
    report.records = check_records(records)
    for item in index.get("unresolved", []):
        report.unresolved.append(
            f"unresolved: {item['site']}: {item['reason']}. fix: reshape the call so the index "
            "can read its method and path (Q-A3: no annotations), then `npm run parity:index`."
        )
    ui, report.unknown_ui_calls = ui_coverage(index)
    mcp = mcp_coverage(tools)
    covers: dict[Entry, list[str]] = {}
    for r in records:
        covers.setdefault(r.entry, []).append(f"exemption {r.kind} ({r.source})")
    for row in rows:
        covers.setdefault(row.entry, []).append(f"baseline row ({row.wave}, {row.source})")
        if row.wave not in WAVES:
            report.records.append(f"baseline: {row.entry}: wave {row.wave!r} is not one of {WAVES}")
        if not row.source.strip():
            report.records.append(f"baseline: {row.entry}: no source")

    def side_present(route: tuple[str, str], fld: str | None, side: str) -> bool:
        if side == "ui":
            calls = ui.get(route, [])
            if fld is None:
                return bool(calls)
            return any(fld in c["body_keys"] for c in calls if c["body"] == "resolved")
        tools_here = mcp.get(route, {})
        if fld is None:
            return bool(tools_here)
        return any(fld in keys for keys in tools_here.values())

    def route_level_covered(route: tuple[str, str], side: str) -> bool:
        return bool(covers.get((route[0], route[1], None, side)))

    # PW0 FR-14: a COVERED side is covered only while each twin has that side itself.
    for r in records:
        if r.kind != "COVERED":
            continue
        for twin in r.backing.get("twin") or ():
            if (
                isinstance(twin, (list, tuple))
                and len(twin) == 2
                and not side_present((str(twin[0]), str(twin[1])), None, r.side)
            ):
                report.records.append(
                    f"record: {r.method} {r.path} side={r.side}: its COVERED twin "
                    f"{twin[0]} {twin[1]} has no {r.side} side, so it covers nothing"
                )

    for route in sorted(routes):
        for fld in [None, *sorted(fields_of(route))]:
            for side in SIDES:
                entry: Entry = (route[0], route[1], fld, side)
                present = side_present(route, fld, side)
                what = f"{route[0]} {route[1]}" + (f" field {fld}" if fld else "") + f" side {side}"
                if present:
                    report.present.add(entry)
                    for c in covers.get(entry, []):
                        report.contradictions.append(
                            f"contradiction: {what} is present, yet {c} still exempts it. fix: "
                            "remove that record or baseline row (BR-3: the baseline only shrinks)."
                        )
                    continue
                report.missing.add(entry)
                if covers.get(entry):
                    continue
                if fld is not None and route_level_covered(route, side):
                    continue
                if fld is not None and side == "ui":
                    unresolved_body = any(c["body"] == "unresolved" for c in ui.get(route, []))
                    if unresolved_body:
                        report.gaps.append(
                            f"gap: {what}: a mounted call's body cannot be read, so its fields are "
                            f"unknown. {FIXES}"
                        )
                        continue
                if side == "mcp":
                    hint = "no deployed tool's ledger call reaches it"
                else:
                    hint = (
                        "no mounted UI call reaches it (index: frontend/parity/ui-call-index.json)"
                    )
                report.gaps.append(f"gap: {what}: {hint}. {FIXES}")
    served_entries = {
        (r[0], r[1], f, s) for r in routes for f in [None, *fields_of(r)] for s in SIDES
    }
    for entry, why in sorted(covers.items(), key=lambda kv: str(kv[0])):
        if entry not in served_entries:
            report.stale.append(
                f"stale: {entry} is not a served write route, field and side, yet "
                f"{', '.join(why)} names it. fix: remove it."
            )
    return report


# ----------------------------------------------------------------------------- the PADR


def padr_decisions(path: Path = PADR) -> dict[str, str] | None:
    """``{id: row text}`` of the PADR's "Parity decisions" table; None without ``0xcc/``."""
    if not path.exists():
        return None
    text = path.read_text("utf-8")
    start = text.find("### Parity decisions")
    if start < 0:
        return {}
    out: dict[str, str] = {}
    for line in text[start:].splitlines()[1:]:
        if line.startswith("#"):
            break
        m = re.match(r"^\|\s*(PD-[A-Za-z0-9-]+)\s*\|(.*)\|\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def require_cross_repo() -> bool:
    """Any of the suite's require switches (``tests/support/siblings.py``, the one reader)."""
    from tests.support import siblings

    return siblings.required()
