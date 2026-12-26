"""VERDICT-VALUE-WIDENING (A2 integration, 2026-12-18; ``contract_tools.VERDICT_VALUE_WIDENED``).

The run contract's ``Verdict.value`` enum gains ``mixed`` (D33) and ``out_of_scope`` (D34) under v1.
Accepted at exactly one path and for exactly those two values; everything else that widens or
narrows an enum stays breaking. The last case runs the widening through the vendored-schema path
the answers contract actually takes (``external``), against the committed run contract.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from src.schemas import contract_tools as tools

from tests.support import classifier_pairs

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "docs" / "schemas" / "miforge-wsp-run-v1.json"
OLD_VALUES = ["improved", "not_significant", "regressed", "no_change", "unmeasured"]


def _doc(values: list[str], name: str = "Verdict") -> dict[str, Any]:
    doc = copy.deepcopy(classifier_pairs.load()["base"])
    doc.setdefault("$defs", {})[name] = {
        "type": "object",
        "properties": {"value": {"type": "string", "enum": list(values)}},
    }
    return doc


def _rows(old: dict[str, Any], new: dict[str, Any]) -> set[tuple[str, bool]]:
    return {(c.row, c.breaking) for c in tools.classify(old, new)}


@pytest.mark.parametrize("added", [["mixed"], ["out_of_scope"], ["mixed", "out_of_scope"]], ids=str)
def test_the_two_a2_values_widen_verdict_value_additively(added: list[str]) -> None:
    assert _rows(_doc(OLD_VALUES), _doc(OLD_VALUES + added)) == {
        (tools.VERDICT_VALUE_WIDENED, False)
    }


def test_any_other_value_gained_stays_breaking() -> None:
    assert _rows(_doc(OLD_VALUES), _doc([*OLD_VALUES, "mixed", "great"])) == {
        ("enum widened", True)
    }


def test_an_old_value_dropped_beside_the_widening_stays_breaking() -> None:
    rows = _rows(_doc(OLD_VALUES), _doc([*OLD_VALUES[1:], "mixed"]))
    assert ("enum widened", True) in rows


def test_the_same_widening_elsewhere_stays_breaking() -> None:
    old, new = _doc(OLD_VALUES, "Other"), _doc([*OLD_VALUES, "mixed"], "Other")
    assert _rows(old, new) == {("enum widened", True)}


def test_the_committed_run_contract_publishes_both_values_and_is_accepted_as_vendored() -> None:
    """The real revision-8 run contract against itself with ``mixed`` and ``out_of_scope``
    removed (revision 8 without them): the answers contract's ``external`` row classifies the
    revised vendored document additive."""
    new_doc = json.loads(RUN.read_text(encoding="utf-8"))
    enum = new_doc["$defs"]["Verdict"]["properties"]["value"]["enum"]
    assert {"mixed", "out_of_scope"} <= set(enum)
    old_doc = copy.deepcopy(new_doc)
    old_doc["$defs"]["Verdict"]["properties"]["value"]["enum"] = [
        v for v in enum if v not in ("mixed", "out_of_scope")
    ]
    blobs = {hashlib.sha256(json.dumps(d).encode()).hexdigest(): d for d in (old_doc, new_doc)}
    sha_old, sha_new = (
        hashlib.sha256(json.dumps(d).encode()).hexdigest() for d in (old_doc, new_doc)
    )
    sid = new_doc["$id"]
    base = classifier_pairs.load()["base"]
    old = copy.deepcopy(base)
    new = copy.deepcopy(base)
    old["external"] = {sid: {"file": RUN.name, "sha256": sha_old}}
    new["external"] = {sid: {"file": RUN.name, "sha256": sha_new}}
    changes = tools.classify(old, new, lambda _sid, sha: blobs.get(sha))
    assert [(c.row, c.breaking) for c in changes] == [("vendored schema revised (additive)", False)]


def test_the_widening_is_recorded_as_the_operators_approval() -> None:
    """Operator decision 2026-12-18 ("Classifier row"): the row carries who approved it and when."""
    from schemas import contract_tools as ct

    assert ct.VERDICT_VALUE_WIDENING_APPROVAL["approved_by"] == "Sean McIntyre (operator)"
    assert ct.VERDICT_VALUE_WIDENING_APPROVAL["approved_on"] == "2026-12-18"
    assert ct.VERDICT_VALUES_ADDED_UNDER_V1 == {"mixed", "out_of_scope"}
