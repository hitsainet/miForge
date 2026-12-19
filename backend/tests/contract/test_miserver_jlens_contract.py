"""The miServer J-Lens status miForge reads is the one miServer publishes (024 FR-024.8, .20).

``clients/miserver.py`` validates every answer against the vendored ``miserver-answers-v1.json``
(key ``GET /api/jlens/status``), and ``services/jlens_impact.py`` reads miServer's field names
(``MISERVER_FIELDS``), which were written from miServer 046 FR-046.24, 047 and 048 before miServer
published the route. This test fails on any of those names the published contract does not
declare, so a rename on miServer's side cannot read as "nothing armed".

Vendored at 024-3 from miServer main e8c4d917 (046, 047-1, 048-1 live); the strict xfail came off
and the tests' provisional contract was deleted, so the scripted miServer is now validated against
the vendored contract as well (024 tasks 8.1, 9.2).
"""

from __future__ import annotations

from typing import Any

from clients import miserver
from services import jlens_impact


def _object(schema: Any, defs: dict[str, Any]) -> dict[str, Any]:
    """Follow ``$ref`` and ``anyOf`` to the object schema (``null`` branches dropped)."""
    while True:
        if "$ref" in schema:
            schema = defs[schema["$ref"].rsplit("/", 1)[-1]]
        elif "anyOf" in schema:
            schema = next(s for s in schema["anyOf"] if s.get("type") != "null")
        else:
            return dict(schema)


def _declared(document: dict[str, Any]) -> dict[str, set[str]]:
    defs = document.get("$defs", {})
    envelope = _object(miserver.status_schema(document), defs)
    data = _object(envelope["properties"]["data"], defs)
    props = data["properties"]
    out = {"status": set(props)}
    for part, key in (("lens", "lenses"), ("watchlist", "watchlists"), ("profile", "profiles")):
        items = _object(props[key]["items"], defs) if key in props else {"properties": {}}
        out[part] = set(items.get("properties", {}))
    return out


def _missing(document: dict[str, Any]) -> dict[str, list[str]]:
    declared = _declared(document)
    missing = {
        part: sorted(set(fields) - declared[part])
        for part, fields in jlens_impact.MISERVER_FIELDS.items()
    }
    missing["status"] = sorted({"lenses", "watchlists", "profiles"} - declared["status"])
    return {k: v for k, v in missing.items() if v}


def test_the_scripted_miserver_reads_the_vendored_contract() -> None:
    """The scripted miServer is validated against the vendored contract, not a private copy."""
    from tests.support.fake_miserver_jlens import contract_document

    assert contract_document() == miserver.contract()
    assert _missing(contract_document()) == {}


def test_the_vendored_contract_declares_what_miforge_reads() -> None:
    assert _missing(miserver.contract()) == {}
