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


def _pattern_added(member: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Third form (ACCEPTED 2026-12-27, D39, miForge 034): an anyOf gains a pattern."""
    old = _patterned()
    new = copy.deepcopy(old)
    new["properties"]["name"]["anyOf"].append(
        member or {"type": "string", "pattern": "^layers\\.[0-9]+\\.weight$"}
    )
    return old, new


def _classify_pair(sid: str, old_doc: dict[str, Any], new_doc: dict[str, Any]) -> set[Any]:
    docs = {"old": old_doc, "new": new_doc}
    old = {"external": {sid: {"file": "x.json", "sha256": "old"}}}
    new = {"external": {sid: {"file": "x.json", "sha256": "new"}}}
    return {(c.row, c.breaking) for c in tools.classify(old, new, lambda _s, sha: docs[sha])}


def test_an_anyof_gaining_a_pattern_member_in_the_bundle_document_is_additive() -> None:
    old, new = _pattern_added()
    assert _classify_pair(BUNDLE, old, new) == {("vendored schema revised (additive)", False)}
    assert any(breaking for _, breaking in _classify_pair(OTHER, old, new))


def test_an_anyof_gaining_a_member_that_is_not_a_bare_pattern_stays_breaking() -> None:
    old, new = _pattern_added({"type": "string", "pattern": "^x$", "maxLength": 3})
    assert any(breaking for _, breaking in _classify_pair(BUNDLE, old, new))
    old, new = _pattern_added()
    new["properties"]["name"]["anyOf"][1]["pattern"] = "^y$"
    assert any(breaking for _, breaking in _classify_pair(BUNDLE, old, new))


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


# Review 034-M (2026-12-27): the third form's two guards that no test pinned.
def test_an_anyof_gaining_a_pattern_and_a_sibling_constraint_stays_breaking() -> None:
    """A narrowing key beside the widened anyOf (here maxLength) is a real break."""
    old, new = _pattern_added()
    new["properties"]["name"]["maxLength"] = 3
    assert any(breaking for _, breaking in _classify_pair(BUNDLE, old, new))


def test_an_anyof_gaining_a_pattern_member_of_another_type_stays_breaking() -> None:
    old, new = _pattern_added({"type": "integer", "pattern": "^1$"})
    assert any(breaking for _, breaking in _classify_pair(BUNDLE, old, new))


def _patterned_twice(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """The second and third forms in one step: an enum becoming an anyOf with two patterns (what a
    consumer pinned at answers revision 5 sees once 025 and 034 have both widened the names)."""
    doc = _patterned()
    doc["properties"]["name"]["anyOf"].append(
        extra or {"type": "string", "pattern": "^layers\\.[0-9]+\\.weight$"}
    )
    return doc


def test_an_enum_gaining_two_patterns_at_once_in_the_bundle_document_is_additive() -> None:
    assert _classify(BUNDLE, _patterned_twice()) == {("vendored schema revised (additive)", False)}


def test_an_enum_gaining_two_patterns_at_once_elsewhere_or_with_a_constraint_stays_breaking() -> (
    None
):
    assert any(breaking for _, breaking in _classify(OTHER, _patterned_twice()))
    bad = {"type": "string", "pattern": "^x$", "maxLength": 3}
    assert any(breaking for _, breaking in _classify(BUNDLE, _patterned_twice(bad)))
    other_type = {"type": "integer", "pattern": "^1$"}
    assert any(breaking for _, breaking in _classify(BUNDLE, _patterned_twice(other_type)))


# ------------------------------------------------------------ WSP-BARRIER-VERDICT-VOCABULARY
# (accepted: operator, 2026-12-28, suite D49; miForge 034-B, run revision 12)


def _set_role_with(values: list[str]) -> dict[str, Any]:
    doc = copy.deepcopy(OLD_RUN)
    doc["$defs"]["SetVerdict"] = {
        "type": "object",
        "properties": {"role": {"type": "string", "enum": values}},
    }
    return doc


def test_the_barrier_row_is_additive_and_names_its_two_sites() -> None:
    assert tools.BARRIER_VERDICT_VOCABULARY_WIDENED in tools.ADDITIVE_ROWS
    assert tools.BARRIER_VERDICT_WIDENINGS == {
        "$defs.Verdict.properties.primary_metric.enum": {"barrier"},
        "$defs.SetVerdict.properties.role.enum": {"capability_text"},
    }


def test_barrier_added_to_the_verdicts_primary_metric_is_additive() -> None:
    got = _classify_run(
        RUN,
        _run_with(["auroc", "fvu", "fidelity", "barrier"]),
        _run_with(["auroc", "fvu", "fidelity"]),
    )
    assert got == {("vendored schema revised (additive)", False)}


def test_capability_text_added_to_a_set_verdicts_role_is_additive() -> None:
    old = _set_role_with(["eval", "everyday_text"])
    new = _set_role_with(["eval", "everyday_text", "capability_text"])
    assert _classify_run(RUN, new, old) == {("vendored schema revised (additive)", False)}


def test_the_barrier_row_admits_nothing_else() -> None:
    old = _set_role_with(["eval", "everyday_text"])
    # Another value at either site.
    assert any(
        b for _, b in _classify_run(RUN, _set_role_with(["eval", "everyday_text", "x"]), old)
    )
    assert any(b for _, b in _classify_run(RUN, _run_with(["auroc", "fvu", "coverage"])))
    # Each site's value at the other site.
    assert any(
        b for _, b in _classify_run(RUN, _set_role_with(["eval", "everyday_text", "barrier"]), old)
    )
    assert any(b for _, b in _classify_run(RUN, _run_with(["auroc", "fvu", "capability_text"])))
    # The same widening in another document, and a value removed.
    assert any(
        b
        for _, b in _classify_run(
            OTHER, _set_role_with(["eval", "everyday_text", "capability_text"]), old
        )
    )
    assert any(b for _, b in _classify_run(RUN, _set_role_with(["eval"]), old))


def test_both_accepted_metrics_gained_at_once_are_additive() -> None:
    """A comparison spanning both rows (answers revision 5's run document had neither fidelity nor
    barrier; PR #15 CI, 2026-12-28) gains both at the one site: the union of the site's rows."""
    got = _classify_run(RUN, _run_with(["auroc", "fvu", "fidelity", "barrier"]))
    assert got == {("vendored schema revised (additive)", False)}


def test_the_union_admits_nothing_beyond_its_rows() -> None:
    assert any(
        b for _, b in _classify_run(RUN, _run_with(["auroc", "fvu", "fidelity", "barrier", "kl"]))
    )
    assert any(
        b for _, b in _classify_run(OTHER, _run_with(["auroc", "fvu", "fidelity", "barrier"]))
    )
    # Fidelity belongs to the primary metric only, never to a set verdict's role.
    old = _set_role_with(["eval", "everyday_text"])
    assert any(
        b
        for _, b in _classify_run(
            RUN, _set_role_with(["eval", "everyday_text", "capability_text", "fidelity"]), old
        )
    )
