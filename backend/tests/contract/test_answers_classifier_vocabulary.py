"""WSP-BUNDLE-VOCABULARY-WIDENING (operator, Sean McIntyre, 2026-12-18; miForge 025, Q-025-A).

A value set in the WSP bundle document (``miforge-wsp-bundle-v1.json``) gaining values, or an
``enum`` becoming ``anyOf[{enum ⊇ old}, {pattern}]``, is additive. The same change in any other
document stays breaking, and a value removed stays breaking.
"""

from __future__ import annotations

import copy
from typing import Any

from schemas import contract_tools as tools

BUNDLE = "https://hitsai.net/schemas/miforge-wsp-bundle-v1.json"
OTHER = "https://hitsai.net/schemas/miforge-other-v1.json"
OLD_KIND = {"type": "string", "enum": ["probe", "sae"]}
OLD_DOC: dict[str, Any] = {
    "type": "object",
    "properties": {"bundle_kind": OLD_KIND, "name": {"type": "string", "enum": ["w"]}},
}


def _classify(sid: str, new_doc: dict[str, Any]) -> set[tuple[str, bool]]:
    docs = {"old": OLD_DOC, "new": new_doc}

    def resolve(_sid: str, sha: str) -> dict[str, Any]:
        return docs[sha]

    old = {"external": {sid: {"file": "x.json", "sha256": "old"}}}
    new = {"external": {sid: {"file": "x.json", "sha256": "new"}}}
    return {(c.row, c.breaking) for c in tools.classify(old, new, resolve)}


def _widened() -> dict[str, Any]:
    doc = copy.deepcopy(OLD_DOC)
    doc["properties"]["bundle_kind"]["enum"].append("jlens_layers")
    return doc


def _patterned() -> dict[str, Any]:
    doc = copy.deepcopy(OLD_DOC)
    doc["properties"]["name"] = {
        "anyOf": [
            {"type": "string", "enum": ["w"]},
            {"type": "string", "pattern": "^lens_layer\\.[0-9]+$"},
        ]
    }
    return doc


def test_the_row_is_additive() -> None:
    assert tools.BUNDLE_VOCABULARY_WIDENED in tools.ADDITIVE_ROWS
    assert BUNDLE in tools.VOCABULARY_DOCUMENTS


def test_an_enum_widened_in_the_bundle_document_is_additive() -> None:
    assert _classify(BUNDLE, _widened()) == {("vendored schema revised (additive)", False)}


def test_an_enum_gaining_a_pattern_in_the_bundle_document_is_additive() -> None:
    assert _classify(BUNDLE, _patterned()) == {("vendored schema revised (additive)", False)}


def test_the_same_widening_elsewhere_stays_breaking() -> None:
    assert any(breaking for _, breaking in _classify(OTHER, _widened()))
    assert any(breaking for _, breaking in _classify(OTHER, _patterned()))


def test_a_value_removed_in_the_bundle_document_stays_breaking() -> None:
    doc = copy.deepcopy(OLD_DOC)
    doc["properties"]["bundle_kind"]["enum"] = ["probe"]
    assert any(breaking for _, breaking in _classify(BUNDLE, doc))
    doc = _patterned()
    doc["properties"]["name"]["anyOf"][0]["enum"] = ["z"]
    assert any(breaking for _, breaking in _classify(BUNDLE, doc))


# ------------------------------------------------------------ WSP-VERDICT-FIDELITY-METRIC
# (operator, Sean McIntyre, 2026-12-19; 025 lens verdict primary_metric fidelity; run revision 9)

RUN = "https://hitsai.net/schemas/miforge-wsp-run-v1.json"
OLD_RUN: dict[str, Any] = {
    "$defs": {
        "Verdict": {
            "type": "object",
            "properties": {"primary_metric": {"type": "string", "enum": ["auroc", "fvu"]}},
        }
    }
}


def _run_with(values: list[str], *, prop: str = "primary_metric") -> dict[str, Any]:
    doc = copy.deepcopy(OLD_RUN)
    doc["$defs"]["Verdict"]["properties"][prop] = {"type": "string", "enum": values}
    return doc


def _classify_run(sid: str, new_doc: dict[str, Any], old_doc: dict[str, Any] = OLD_RUN) -> set:
    docs = {"old": old_doc, "new": new_doc}
    old = {"external": {sid: {"file": "r.json", "sha256": "old"}}}
    new = {"external": {sid: {"file": "r.json", "sha256": "new"}}}
    return {(c.row, c.breaking) for c in tools.classify(old, new, lambda _s, sha: docs[sha])}


def test_the_metric_row_is_additive() -> None:
    assert tools.VERDICT_METRIC_WIDENED in tools.ADDITIVE_ROWS
    assert tools.VERDICT_METRICS_ADDED == {"fidelity"}


def test_fidelity_added_to_the_verdicts_primary_metric_is_additive() -> None:
    got = _classify_run(RUN, _run_with(["auroc", "fvu", "fidelity"]))
    assert got == {("vendored schema revised (additive)", False)}


def test_another_value_or_site_or_document_stays_breaking() -> None:
    assert any(b for _, b in _classify_run(RUN, _run_with(["auroc", "fvu", "kl"])))
    assert any(b for _, b in _classify_run(OTHER, _run_with(["auroc", "fvu", "fidelity"])))
    other_site = _run_with(["auroc", "fvu"], prop="other_metric")
    widened_site = _run_with(["auroc", "fvu", "fidelity"], prop="other_metric")
    assert any(b for _, b in _classify_run(RUN, widened_site, other_site))
    assert any(b for _, b in _classify_run(RUN, _run_with(["auroc", "fidelity"])))
