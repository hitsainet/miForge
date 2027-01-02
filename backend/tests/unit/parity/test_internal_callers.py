"""``INTERNAL`` exemptions prove their caller (ENH-014 PW0 FR-13; Q-B2 a).

Each ``INTERNAL`` record names a function in a sibling that sends the route. The sibling is read
as DATA (ADR-001: no sibling code runs here): its module is parsed, the function's one call of the
client's send helper is resolved through the module's ``ROUTES`` table to a method and a path,
and that must be the record's route; the module the record says calls the function must call it.
Absent sibling: a loud skip, a failure under ``MIFORGE_REQUIRE_CROSS_REPO_CHECKS=1``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.support import siblings
from tests.support.mcp_ledger import normalise
from tests.support.parity.records import EXEMPTIONS, Exemption

SEND_HELPERS = frozenset({"_json", "_bytes", "_send"})
INTERNAL = sorted(
    {
        (r.method, r.path, tuple(sorted(r.backing.items()))): r
        for r in EXEMPTIONS
        if r.kind == "INTERNAL"
    }.values(),
    key=lambda r: (r.path, r.method),
)


def _root(record: Exemption) -> Path:
    sibling = {"miWorkbench": siblings.MIWORKBENCH}[record.backing["repo"]]
    located = siblings.locate(sibling)
    if not (located.path / record.backing["module"]).is_file():
        siblings.absent(
            siblings.not_checked_out(
                sibling, located, f"the INTERNAL caller of {record.method} {record.path} is unread"
            )
        )
    return located.path


def _routes_table(tree: ast.Module) -> dict[str, tuple[str, str]]:
    for node in ast.walk(tree):
        target = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            first = node.targets[0]
            target, value = (first.id if isinstance(first, ast.Name) else None), node.value
        if target == "ROUTES" and isinstance(value, ast.Dict):
            out = {}
            for k, v in zip(value.keys, value.values, strict=True):
                if isinstance(k, ast.Constant) and isinstance(v, ast.Tuple):
                    method, path = (e.value for e in v.elts if isinstance(e, ast.Constant))
                    out[str(k.value)] = (str(method), str(path))
            return out
    return {}


def _function(tree: ast.Module, dotted: str) -> ast.FunctionDef | None:
    cls_name, _, fn_name = dotted.rpartition(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == fn_name:
                    return item
    return None


def resolve(root: Path, record: Exemption) -> list[tuple[str, str]]:
    """The ``(METHOD, normalised path)`` each send in the record's function reaches."""
    tree = ast.parse((root / record.backing["module"]).read_text("utf-8"))
    routes = _routes_table(tree)
    assert len(routes) >= 5, f"cannot see: {record.backing['module']} has no ROUTES table"
    fn = _function(tree, record.backing["function"])
    assert fn is not None, f"{record.backing['function']} is not in {record.backing['module']}"
    sent = []
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in SEND_HELPERS
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            method, path = routes[str(node.args[0].value)]
            sent.append((method, normalise("/api/v1" + path)))
    return sent


def callers(root: Path, record: Exemption) -> int:
    name = record.backing["function"].rpartition(".")[2]
    tree = ast.parse((root / record.backing["called_from"]).read_text("utf-8"))
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
    )


def test_there_are_internal_records() -> None:
    # The bundle import left this set 2026-12-21: the UI and forge_wsp_import_bundle reach it.
    assert {(r.method, r.path) for r in INTERNAL} == {
        ("POST", "/api/v1/wsp/candidates/{}/evaluate"),
    }


@pytest.mark.parametrize("record", INTERNAL, ids=lambda r: f"{r.method} {r.path}")
def test_the_named_function_sends_the_route_once(record: Exemption) -> None:
    root = _root(record)
    assert resolve(root, record) == [
        (record.method, record.path)
    ], f"{record.backing['function']} does not send {record.method} {record.path} exactly once"


@pytest.mark.parametrize("record", INTERNAL, ids=lambda r: f"{r.method} {r.path}")
def test_the_named_module_calls_the_function(record: Exemption) -> None:
    root = _root(record)
    assert callers(root, record) >= 1, (
        f"{record.backing['called_from']} never calls {record.backing['function']}: the route has "
        "no caller, so it is not INTERNAL"
    )
