"""CHECKPOINT-MANIFEST-FOLD (operator, Sean McIntyre, 2026-12-19; 026 fold manifest, D-026-M1).

Inside ``checkpoint-manifest-v1.json`` only: ``signal_source`` or ``optimizer`` becoming nullable
(``anyOf[X, null]``) and ``CheckpointManifestV1`` gaining an ``allOf`` of ``if not applied_patch
then ...`` members are additive. The same changes in any other document, an ``allOf`` member not
keyed on ``applied_patch``, or X itself changed, stay breaking. The real 026 pair (the manifest at
the branch base against the committed one) classifies as one additive revision.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from schemas import contract_tools as tools

REPO = Path(__file__).resolve().parents[3]
MANIFEST = "https://hitsai.net/schemas/checkpoint-manifest-v1.json"
OTHER = "https://hitsai.net/schemas/miforge-other-v1.json"
#: The manifest before 026, byte for byte (feat/026-build's base, origin/main 9f3f9f62).
PRE_026 = Path(__file__).resolve().parent / "fixtures" / "checkpoint-manifest-v1.pre-026.json"
ADDITIVE = {("vendored schema revised (additive)", False)}

OLD_DOC: dict[str, Any] = {
    "$defs": {
        "OptimizerIdentity": {"type": "object"},
        "CheckpointManifestV1": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "optimizer": {"$ref": "#/$defs/OptimizerIdentity", "description": "o"},
                "signal_source": {"type": "string", "enum": ["corpus", "reward"], "title": "S"},
            },
        },
    },
    "$ref": "#/$defs/CheckpointManifestV1",
}
CONDITION = {
    "if": {"not": {"required": ["applied_patch"]}},
    "then": {"properties": {"optimizer": {"type": "object"}}},
}


def _classify(sid: str, old_doc: dict[str, Any], new_doc: dict[str, Any]) -> set[tuple[str, bool]]:
    docs = {"old": old_doc, "new": new_doc}

    def resolve(_sid: str, sha: str) -> dict[str, Any]:
        return docs[sha]

    old = {"external": {sid: {"file": "x.json", "sha256": "old"}}}
    new = {"external": {sid: {"file": "x.json", "sha256": "new"}}}
    return {(c.row, c.breaking) for c in tools.classify(old, new, resolve)}


def _relaxed() -> dict[str, Any]:
    doc = copy.deepcopy(OLD_DOC)
    props = doc["$defs"]["CheckpointManifestV1"]["properties"]
    props["optimizer"] = {
        "anyOf": [{"$ref": "#/$defs/OptimizerIdentity"}, {"type": "null"}],
        "description": "o, null with applied_patch",
    }
    props["signal_source"] = {
        "anyOf": [{"type": "string", "enum": ["corpus", "reward"]}, {"type": "null"}],
        "title": "S",
    }
    doc["$defs"]["CheckpointManifestV1"]["allOf"] = [copy.deepcopy(CONDITION)]
    return doc


def test_the_row_is_additive() -> None:
    assert tools.FOLD_MANIFEST_RELAXED in tools.ADDITIVE_ROWS
    assert MANIFEST in tools.FOLD_MANIFEST_DOCUMENTS


def test_the_relaxation_in_the_manifest_is_additive() -> None:
    assert _classify(MANIFEST, OLD_DOC, _relaxed()) == ADDITIVE


def test_the_same_relaxation_elsewhere_stays_breaking() -> None:
    assert any(breaking for _, breaking in _classify(OTHER, OLD_DOC, _relaxed()))


def test_a_condition_not_keyed_on_applied_patch_stays_breaking() -> None:
    doc = _relaxed()
    doc["$defs"]["CheckpointManifestV1"]["allOf"][0]["if"] = {"not": {"required": ["step"]}}
    assert any(breaking for _, breaking in _classify(MANIFEST, OLD_DOC, doc))


def test_an_existing_allof_changed_stays_breaking() -> None:
    old = _relaxed()
    new = copy.deepcopy(old)
    new["$defs"]["CheckpointManifestV1"]["allOf"].append(copy.deepcopy(CONDITION))
    assert any(breaking for _, breaking in _classify(MANIFEST, old, new))


def test_the_old_value_changed_beside_the_null_stays_breaking() -> None:
    doc = _relaxed()
    doc["$defs"]["CheckpointManifestV1"]["properties"]["signal_source"]["anyOf"][0]["enum"] = [
        "corpus"
    ]
    assert any(breaking for _, breaking in _classify(MANIFEST, OLD_DOC, doc))


def test_another_field_made_nullable_stays_breaking() -> None:
    old = copy.deepcopy(OLD_DOC)
    old["$defs"]["CheckpointManifestV1"]["properties"]["step"] = {"type": "integer"}
    new = copy.deepcopy(old)
    new["$defs"]["CheckpointManifestV1"]["properties"]["step"] = {
        "anyOf": [{"type": "integer"}, {"type": "null"}]
    }
    assert any(breaking for _, breaking in _classify(MANIFEST, old, new))


def test_the_real_026_manifest_change_is_additive_under_the_row() -> None:
    old_text = PRE_026.read_text("utf-8")
    new_text = (REPO / "docs" / "schemas" / "checkpoint-manifest-v1.json").read_text("utf-8")
    assert _classify(MANIFEST, json.loads(old_text), json.loads(new_text)) == ADDITIVE
