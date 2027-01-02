# Origin: miDataworks (Onegaishimas/miDataworks)
#   backend/tests/unit/contract/test_answers_classifier.py @ 6b50a8f4
# Mode: adapt (docs/REUSE.md). Kept: every pair test and writer test. Changed: miForge's
# imports and the next major's file name; train CL (2026-11-29): the two new rows, and the
# synthetic writer tests pass an empty code-set registry (they declare no set).
"""The writer classifies every difference and refuses a breaking one (021 FR-021.19; FTASKS 1.7).

One synthetic before-and-after pair per row of the table (miServer FR-044.16's rows, kept identical,
MF8), from ``tests/support/fixtures/answer_classifier_pairs.json``, plus unlisted changes, which
must come out breaking: the classifier fails closed. Then the writer on a planted file: a removal
is refused and leaves the committed bytes as they were; an additive change raises ``revision`` by
exactly one.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from schemas import answers_contract
from schemas import contract_tools as tools
from tests.support import classifier_pairs

PAIRS = classifier_pairs.load()
REPORTED = classifier_pairs.run(tools.classify, PAIRS)


@pytest.mark.parametrize("pair", PAIRS["pairs"], ids=[p["id"] for p in PAIRS["pairs"]])
def test_each_pair_reports_its_row(pair: dict[str, Any]) -> None:
    row, is_breaking = pair["expect"]
    rows = REPORTED[pair["id"]]
    assert [row, is_breaking] in rows, rows
    assert any(brk for _, brk in rows) is pair["breaking"], rows


#: ENH-014's gating rows (operator, 2026-11-30): their pairs are in
#: ``test_answers_classifier_gating.py``, not the shared file, which miServer's ``origin/main``
#: classifies too and whose row 3 reads miServer's ``x-variants`` (that file's docstring).
GATING_ROWS = {
    tools.NEWLY_GATED,
    tools.CONDITIONAL_FORM_ADDED,
    tools.NEWLY_COVERED_WITH_GATE,
    # ENH016-APPROVAL-RESULT-UNION (suite D62): its cases are in test_answers_classifier_gating.py.
    tools.APPROVAL_RESULT_MEMBER_ADDED,
    # ROLE-SET-WIDENING (operator, 2026-12-13): its cases are in test_answers_classifier_gating.py.
    tools.ROLE_SET_WIDENED,
    # RESPONSE-UNION-MEMBER-ADDED (operator, 2026-12-18): its cases are in
    # test_answers_classifier_gating.py.
    tools.RESPONSE_UNION_MEMBER_ADDED,
    # RUN-LOG-BLOCK-ADDED (operator, Sean McIntyre, 2026-12-18; 027 OQ-027-1): its cases are in
    # test_answers_classifier_gating.py.
    tools.RUN_LOG_BLOCK_ADDED,
    # CHECKPOINT-MANIFEST-FOLD (operator, Sean McIntyre, 2026-12-19; 026 fold manifest): its cases
    # are in test_answers_classifier_fold_manifest.py.
    tools.FOLD_MANIFEST_RELAXED,
    # CHECKPOINT-MANIFEST-IMPORT (PROPOSED 2026-12-23, awaiting the operator's attribution): its
    # cases are in test_answers_classifier_import_manifest.py.
    tools.IMPORT_MANIFEST_RELAXED,
    # CHECKPOINT-INDEX-SIGNAL-SOURCE-NULLABLE (operator, Sean McIntyre, 2026-12-25): its cases are
    # in test_answers_classifier_index_signal_source.py.
    tools.INDEX_SIGNAL_SOURCE_NULLABLE,
    # VERDICT-VALUE-WIDENING (A2 integration 2026-12-18): test_answers_classifier_verdict_values.py.
    tools.VERDICT_VALUE_WIDENED,
    # STOP-REASON-WIDENING (016 FR-016.56): test_answers_classifier_stop_reasons.py.
    tools.STOP_REASON_WIDENED,
    # WSP-BUNDLE-VOCABULARY-WIDENING (operator, Sean McIntyre, 2026-12-18): its cases are in
    # test_answers_classifier_vocabulary.py.
    tools.BUNDLE_VOCABULARY_WIDENED,
    # WSP-VERDICT-FIDELITY-METRIC (operator, Sean McIntyre, 2026-12-19): its cases are in
    # test_answers_classifier_vocabulary.py.
    tools.VERDICT_METRIC_WIDENED,
    # WSP-BARRIER-VERDICT-VOCABULARY (operator, 2026-12-28, suite D49; 034-B): its cases are in
    # test_answers_classifier_vocabulary.py.
    tools.BARRIER_VERDICT_VOCABULARY_WIDENED,
    # APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A): its
    # cases are in test_answers_classifier_marker_moved.py.
    tools.MARKER_MOVED_TO_NEW_ACTION,
}


def test_every_row_of_the_table_has_a_pair() -> None:
    rows = {pair["expect"][0] for pair in PAIRS["pairs"]}
    table = (set(tools.ADDITIVE_ROWS) - GATING_ROWS) | {
        "removed",
        "retyped",
        "made required",
        "enum widened",
        "sometimes absent",
        "moved between responses and excluded",
        tools.INTRODUCED,
        tools.UNLISTED,
    }
    assert rows == table


def test_only_the_named_rows_are_additive() -> None:
    assert tools.ADDITIVE_ROWS == {
        "new route",
        "new status code",
        "new optional field",
        "new always-sent field",
        "descriptive",
        "vendored schema revised (additive)",
        "code set introduced",
        # ENH014-CLASSIFIER-GATING and ENH014-D10-ROW3 (operator, 2026-11-30).
        "newly gated",
        "conditional form added",
        "newly covered with its gate",
        # ENH016-APPROVAL-RESULT-UNION (suite D62, operator, 2026-12-10).
        "approval result member added",
        # ROLE-SET-WIDENING (operator, 2026-12-13): `test_answers_classifier_gating.py`.
        "role code set widened",
        # RESPONSE-UNION-MEMBER-ADDED (operator, 2026-12-18): `test_answers_classifier_gating.py`.
        "response union member added",
        # RUN-LOG-BLOCK-ADDED (operator, 2026-12-18): `test_answers_classifier_gating.py`.
        "discriminated union member added",
        # CHECKPOINT-MANIFEST-FOLD (operator, Sean McIntyre, 2026-12-19; 026 fold manifest):
        # `test_answers_classifier_fold_manifest.py`.
        "fold manifest relaxed",
        # CHECKPOINT-MANIFEST-IMPORT (PROPOSED 2026-12-23):
        # `test_answers_classifier_import_manifest.py`.
        "import manifest relaxed",
        # CHECKPOINT-INDEX-SIGNAL-SOURCE-NULLABLE (operator, Sean McIntyre, 2026-12-25):
        # `test_answers_classifier_index_signal_source.py`.
        "checkpoint index signal source nullable",
        # VERDICT-VALUE-WIDENING (A2, 2026-12-18): `test_answers_classifier_verdict_values.py`.
        "verdict value widened (A2, D33/D34)",
        # STOP-REASON-WIDENING (016 FR-016.56): `test_answers_classifier_stop_reasons.py`.
        "stop reason widened (A2, D34)",
        # WSP-BUNDLE-VOCABULARY-WIDENING (operator, Sean McIntyre, 2026-12-18; miForge 025,
        # Q-025-A): `test_answers_classifier_vocabulary.py`.
        "bundle vocabulary widened",
        # WSP-VERDICT-FIDELITY-METRIC (operator, Sean McIntyre, 2026-12-19; 025 lens verdict
        # primary_metric fidelity): `test_answers_classifier_vocabulary.py`.
        "verdict primary metric widened",
        # WSP-BARRIER-VERDICT-VOCABULARY (operator, 2026-12-28, suite D49; miForge 034-B):
        # `test_answers_classifier_vocabulary.py`.
        "barrier verdict vocabulary widened",
        # APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A):
        # `test_answers_classifier_marker_moved.py`.
        "approval marker moved to a new action",
    }
    assert tools.Change("p", tools.INTRODUCED).breaking
    assert not tools.Change("p", tools.CODE_SET_INTRODUCED).breaking
    assert tools.Change("p", tools.UNLISTED).breaking
    assert tools.Change("p", "a row nobody named").breaking


def test_a_rename_is_a_removal_plus_an_addition() -> None:
    rename = next(p for p in PAIRS["pairs"] if p.get("note", "").startswith("a rename"))
    rows = REPORTED[rename["id"]]
    assert ["removed", True] in rows and ["new optional field", False] in rows


def test_equal_documents_have_no_change() -> None:
    assert tools.classify(copy.deepcopy(PAIRS["base"]), copy.deepcopy(PAIRS["base"])) == []


def test_a_change_two_references_down_is_seen_through_equal_text() -> None:
    """The route's own schema text is equal (``$ref`` Item); the change is inside ``Sub``."""
    new = copy.deepcopy(PAIRS["base"])
    del new["$defs"]["Sub"]["properties"]["z"]
    assert ("removed", True) in {(c.row, c.breaking) for c in tools.classify(PAIRS["base"], new)}


def test_a_changed_external_document_without_a_resolver_fails_closed() -> None:
    new = copy.deepcopy(PAIRS["base"])
    new["external"]["https://example.test/doc.json"]["sha256"] = "sha-add"
    assert {(c.row, c.breaking) for c in tools.classify(PAIRS["base"], new)} == {
        (tools.UNLISTED, True)
    }


# -- the writer -----------------------------------------------------------------------------------


def _body() -> dict[str, Any]:
    body = copy.deepcopy(PAIRS["base"])
    body["external"] = {}
    del body["$defs"]["Item"]["properties"]["doc"]
    body["$defs"]["Item"]["required"].remove("doc")
    return body


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_writer_writes_revision_1_then_refuses_a_removal(tmp_path: Path) -> None:
    path = tmp_path / answers_contract.CONTRACT_FILENAME
    first = answers_contract.write(_body(), path, code_sets={})
    assert first["revision"] == 1
    assert first["content_sha256"] == tools.content_digest(first)
    assert answers_contract.problems(json.loads(path.read_text(encoding="utf-8"))) == []
    before = _sha(path)
    smaller = _body()
    del smaller["$defs"]["Item"]["properties"]["opt"]
    with pytest.raises(
        answers_contract.BreakingAnswerChange, match=re.escape("miforge-answers-v2.json")
    ):
        answers_contract.write(smaller, path, code_sets={})
    assert _sha(path) == before


def test_the_refusal_names_each_change_and_its_row(tmp_path: Path) -> None:
    path = tmp_path / answers_contract.CONTRACT_FILENAME
    answers_contract.write(_body(), path, code_sets={})
    smaller = _body()
    del smaller["$defs"]["Item"]["properties"]["opt"]
    with pytest.raises(answers_contract.BreakingAnswerChange) as refused:
        answers_contract.write(smaller, path, code_sets={})
    assert "$defs.Item.properties.opt: removed" in str(refused.value)


def test_an_additive_change_raises_the_revision_by_exactly_one(tmp_path: Path) -> None:
    path = tmp_path / answers_contract.CONTRACT_FILENAME
    answers_contract.write(_body(), path, code_sets={})
    bigger = _body()
    bigger["$defs"]["Item"]["properties"]["a2"] = {"type": "integer"}
    bigger["$defs"]["Item"]["required"].append("a2")
    doc = answers_contract.write(bigger, path, code_sets={})
    assert doc["revision"] == 2
    assert json.loads(path.read_text(encoding="utf-8"))["revision"] == 2


def test_an_equal_body_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / answers_contract.CONTRACT_FILENAME
    answers_contract.write(_body(), path, code_sets={})
    before = _sha(path)
    assert answers_contract.write(_body(), path, code_sets={})["revision"] == 1
    assert _sha(path) == before


# -- train CL: the declaration check and the open-object condition --------------------------------


def _declared(**node: Any) -> dict[str, Any]:
    doc = copy.deepcopy(PAIRS["base"])
    doc["$defs"]["Item"]["properties"]["opt"].update(node)
    return doc


@pytest.mark.parametrize(
    ("node", "registry", "problem"),
    [
        ({"enum": ["p", "q"], "x-code-set": "S"}, {"S": {"enum": ["q", "p"]}}, None),
        ({"const": "p", "x-code-set": "S"}, {"S": {"const": "p"}}, None),
        ({"pattern": "^p", "x-code-set": "S"}, {"S": {"pattern": "^p"}}, None),
        ({"enum": ["p", "q"], "x-code-set": "S"}, {}, "names no registry entry"),
        ({"enum": ["p", "q"], "x-code-set": "S"}, {"S": {"enum": ["p"]}}, "is not the code's set"),
        ({"enum": ["p"], "x-code-set": "S"}, {"S": {"enum": ["p", "q"]}}, "is not the code's set"),
        ({"const": "p", "x-code-set": "S"}, {"S": {"const": "q"}}, "is not the code's"),
        ({"pattern": "^p", "x-code-set": "S"}, {"S": {"enum": ["p"]}}, "proves"),
        ({"x-code-set": "S"}, {"S": {"enum": ["p"]}}, "needs exactly one"),
        ({"enum": ["p"], "const": "p", "x-code-set": "S"}, {"S": {"enum": ["p"]}}, "exactly one"),
        ({"enum": ["p"], "x-code-set": ""}, {}, "is not a registry name"),
        ({}, {"S": {"enum": ["p"]}}, "declared by no node"),
    ],
)
def test_code_set_problems(
    node: dict[str, Any], registry: dict[str, dict[str, Any]], problem: str | None
) -> None:
    found = tools.code_set_problems(_declared(**node), registry)
    if problem is None:
        assert found == []
    else:
        assert len(found) == 1 and problem in found[0], found


def test_a_closed_object_is_not_narrowed_by_a_new_field() -> None:
    """Gap 1's own condition: only an open object let the key through before."""
    old, new = copy.deepcopy(PAIRS["base"]), copy.deepcopy(PAIRS["base"])
    for doc in (old, new):
        doc["$defs"]["Other"]["additionalProperties"] = False
    new["$defs"]["Other"]["properties"]["e"] = {"enum": ["x"]}
    changes = tools.classify(old, new)
    assert sorted((c.row, c.breaking) for c in changes) == [("new optional field", False)]


def test_a_changed_pattern_is_unlisted_with_or_without_a_declaration() -> None:
    for declared in ({}, {tools.CODE_SET: "x.RE"}):
        old, new = _declared(pattern="^p", **declared), _declared(pattern="^q", **declared)
        assert [(c.row, c.breaking) for c in tools.classify(old, new)] == [(tools.UNLISTED, True)]


# -- train CL review (2026-11-29): two survivors ---------------------------------------------------


@pytest.mark.parametrize("declared", ["", 1, True, None])
def test_a_declaration_that_names_nothing_is_not_evidence(declared: Any) -> None:
    """Only a non-empty name is a declaration: ``x-code-set: ""`` or a non-string leaves the
    introduced enum breaking (control D3, ``declared is not None``, survived the suite)."""
    old = copy.deepcopy(PAIRS["base"])
    new = _declared(enum=["p"], **{tools.CODE_SET: declared})
    rows = {(c.path.rsplit(".", 1)[-1], c.row, c.breaking) for c in tools.classify(old, new)}
    assert ("enum", tools.INTRODUCED, True) in rows, rows
    assert all(row != tools.CODE_SET_INTRODUCED for _, row, _ in rows), rows


def test_gap_1_walks_a_new_fields_then_but_not_its_if() -> None:
    """A condition constrains nothing, but its consequence does: an enum under ``then`` in a new
    field of an open object is a narrowing (control G5, ``then`` skipped, survived the suite)."""
    old, new = copy.deepcopy(PAIRS["base"]), copy.deepcopy(PAIRS["base"])
    new["$defs"]["Other"]["properties"]["e"] = {
        "type": "object",
        "if": {"properties": {"a": {"const": "x"}}},
        "then": {"properties": {"b": {"enum": ["y"]}}},
    }
    rows = sorted((c.path, c.row, c.breaking) for c in tools.classify(old, new))
    assert [r for r in rows if r[1] == tools.INTRODUCED] == [
        ("$defs.Other.properties.e.then.properties.b.enum", tools.INTRODUCED, True)
    ], rows
