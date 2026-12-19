"""miDataworks' ``midataworks-calibration-ref-cases.json`` through miForge's own validator
(FR-028.34, FTASKS 12.7, FTID §10; push 027-DV-F).

miDataworks owns the case file and publishes it beside the dataset-version schema (027-P1);
byte identity is asserted once, in ``test_schema_sync.py`` (``OWNERSHIP``). Here each case's
``document_fragment`` is put into the stored pre-027 fixture
(``tests/support/fixtures/midataworks_export/midataworks-dataset-version.json``): target
``calibration`` as the one entry of ``content.calibration``; target ``overlap`` as the overlap of
a J-Lens ``fit_corpus`` mark set on the fixture's first split (renamed ``fit``) (the mark is
miDataworks' own ``jlens_manifests/fit_corpus.json`` mark, copied below). Then
``contract_validator.failures`` must answer the case's ``expect``.

Controls (FTASKS 12.7): one byte changed in the vendored schema (sync red); one case's
``expect`` flipped (runner red); the pre-027 schema restored (``rule_paired_rater_*`` red).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from services.parts import contract_validator as cv

CASES_PATH = cv.schema_dir() / "midataworks-calibration-ref-cases.json"
FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "support"
    / "fixtures"
    / "midataworks_export"
    / "midataworks-dataset-version.json"
)
CASES: dict[str, Any] = json.loads(CASES_PATH.read_bytes())
#: 14 cases at miDataworks 027-P1 (6751514f); a runner that reads none must fail.
MIN_CASES = 14

#: miDataworks' fit_corpus J-Lens mark (backend/tests/unit/contract/fixtures/jlens_manifests/).
FIT_CORPUS_MARK: dict[str, Any] = {
    "band_basis": {
        "reason": "miWorkbench's fitting default for this model",
        "reference": "jlens.py fit default",
        "source": "miworkbench_fit_default",
        "tokenizer_revision": None,
        "upstream_max_chars": None,
    },
    "concept_share_cap": 0.0,
    "independence_warnings": [],
    "max_chars": 550,
    "min_chars": 400,
    "model_id": "meta-llama/Llama-3.1-8B-Instruct",
    "n": 1200,
    "origin_counts": {"baseline": 1200, "concept": 0},
    "overlap": {
        "against": ["7b5d1d0e-0000-4000-8000-0000000000e1"],
        "counts": {"containment": 1, "exact": 0, "near": 2, "rows_unmeasured": 0},
        "report_ids": ["rep_overlap_1"],
        "state": "checked",
    },
    "reference": True,
    "seed": 20261209,
    "set_kind": "fit_corpus",
    "subject_model": None,
    "token_check": None,
    "unit": "characters",
}


def _fixture() -> dict[str, Any]:
    return json.loads(FIXTURE.read_bytes())


def _overlap_wrapper() -> dict[str, Any]:
    doc = _fixture()
    split = doc["content"]["splits"][0]
    split["name"] = "fit"  # the schema holds a fit_corpus mark to the split named "fit"
    split["jlens"] = copy.deepcopy(FIT_CORPUS_MARK)
    return doc


def _manifest(case: dict[str, Any]) -> dict[str, Any]:
    fragment = copy.deepcopy(case["document_fragment"])
    if case["target"] == "calibration":
        doc = _fixture()
        doc["content"]["calibration"] = [fragment]
        return doc
    assert case["target"] == "overlap", case["name"]
    doc = _overlap_wrapper()
    doc["content"]["splits"][0]["jlens"]["overlap"] = fragment
    return doc


def test_the_case_file_names_the_schema_the_validator_reads():
    assert CASES["version"] == 1
    assert CASES["schema"] == cv.SCHEMA_FILENAME
    assert len(CASES["cases"]) >= MIN_CASES
    assert {c["expect"] for c in CASES["cases"]} == {"accept", "refuse"}
    assert {c["target"] for c in CASES["cases"]} == {"calibration", "overlap"}


def test_the_pre_027_fixture_and_both_wrappers_validate():
    assert cv.failures(_fixture()) == []
    assert cv.failures(_overlap_wrapper()) == []


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda c: c["name"])
def test_each_case(case: dict[str, Any]):
    found = cv.failures(_manifest(case))
    if case["expect"] == "accept":
        assert not found, [f.message for f in found]
    else:
        assert found, f"{case['name']} was accepted: {case['reason']}"
