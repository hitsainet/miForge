"""STOP-REASON-WIDENING (016 FR-016.56, 2026-12-19; ``contract_tools.STOP_REASON_WIDENED``).

The run contract's root ``stop_reason`` gains ``abstained`` under v1. The answers contract vendors
the run contract (``external``), so the widening is classified on that path: accepted for exactly
that value, and anything else gained beside it stays breaking.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from src.schemas import contract_tools as tools

from tests.support import classifier_pairs

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "docs" / "schemas" / "miforge-wsp-run-v1.json"


def _enum(doc: dict[str, Any]) -> list[str]:
    return doc["properties"]["stop_reason"]["anyOf"][0]["enum"]


def _vendored(old_doc: dict[str, Any], new_doc: dict[str, Any]) -> set[tuple[str, bool]]:
    blobs = {hashlib.sha256(json.dumps(d).encode()).hexdigest(): d for d in (old_doc, new_doc)}
    sha_old, sha_new = (
        hashlib.sha256(json.dumps(d).encode()).hexdigest() for d in (old_doc, new_doc)
    )
    sid = new_doc["$id"]
    base = classifier_pairs.load()["base"]
    old, new = copy.deepcopy(base), copy.deepcopy(base)
    old["external"] = {sid: {"file": RUN.name, "sha256": sha_old}}
    new["external"] = {sid: {"file": RUN.name, "sha256": sha_new}}
    return {(c.row, c.breaking) for c in tools.classify(old, new, lambda _s, sha: blobs.get(sha))}


def _without_abstained() -> tuple[dict[str, Any], dict[str, Any]]:
    new_doc = json.loads(RUN.read_text(encoding="utf-8"))
    assert "abstained" in _enum(new_doc)
    old_doc = copy.deepcopy(new_doc)
    old_doc["properties"]["stop_reason"]["anyOf"][0]["enum"] = [
        v for v in _enum(new_doc) if v != "abstained"
    ]
    return old_doc, new_doc


def test_the_committed_run_contract_publishes_abstained_and_is_accepted_as_vendored() -> None:
    old_doc, new_doc = _without_abstained()
    assert _vendored(old_doc, new_doc) == {("vendored schema revised (additive)", False)}


def test_another_value_gained_beside_abstained_stays_breaking() -> None:
    old_doc, new_doc = _without_abstained()
    new_doc["properties"]["stop_reason"]["anyOf"][0]["enum"].append("gave_up")
    assert any(brk for _, brk in _vendored(old_doc, new_doc))


def test_the_row_is_additive_and_carries_its_approval() -> None:
    assert tools.STOP_REASON_WIDENED in tools.ADDITIVE_ROWS
    assert tools.STOP_REASONS_ADDED_UNDER_V1 == {"abstained"}
    assert tools.STOP_REASON_WIDENING_APPROVAL["approved_on"] == "2026-12-19"
