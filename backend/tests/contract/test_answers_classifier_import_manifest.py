"""CHECKPOINT-MANIFEST-IMPORT (PROPOSED 2026-12-23, awaiting the operator's attribution).

A saved base (miForge 024 11.2, option A) carries ``imported_from`` and null ``signal_source`` and
``optimizer``. The existing fold conditions widen from ``not S`` to ``not anyOf[S, I]`` with
``then`` unchanged, so a manifest carrying neither field is held exactly as before. The real pair
(the manifest at the branch base against the committed one) is one additive revision; the same
widening in another document, a changed ``then``, or a disjunct keyed on another field is breaking.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema

from schemas import contract_tools as tools

REPO = Path(__file__).resolve().parents[3]
MANIFEST = "https://hitsai.net/schemas/checkpoint-manifest-v1.json"
OTHER = "https://hitsai.net/schemas/miforge-other-v1.json"
#: The manifest before this change, byte for byte (origin/main 99e4cbc5).
PRE_IMPORT = Path(__file__).resolve().parent / "fixtures" / "checkpoint-manifest-v1.pre-import.json"
CURRENT = REPO / "docs" / "schemas" / "checkpoint-manifest-v1.json"
ADDITIVE = {("vendored schema revised (additive)", False)}


def _classify(sid: str, old_doc: dict[str, Any], new_doc: dict[str, Any]) -> set[tuple[str, bool]]:
    docs = {"old": old_doc, "new": new_doc}

    def resolve(_sid: str, sha: str) -> dict[str, Any]:
        return docs[sha]

    old = {"external": {sid: {"file": "x.json", "sha256": "old"}}}
    new = {"external": {sid: {"file": "x.json", "sha256": "new"}}}
    return {(c.row, c.breaking) for c in tools.classify(old, new, resolve)}


def _pair() -> tuple[dict[str, Any], dict[str, Any]]:
    return json.loads(PRE_IMPORT.read_text("utf-8")), json.loads(CURRENT.read_text("utf-8"))


def test_the_real_change_is_additive_under_the_row() -> None:
    old, new = _pair()
    assert _classify(MANIFEST, old, new) == ADDITIVE


def test_the_same_change_in_another_document_is_breaking() -> None:
    old, new = _pair()
    assert any(breaking for _, breaking in _classify(OTHER, old, new))


def test_a_changed_then_is_breaking() -> None:
    old, new = _pair()
    bad = copy.deepcopy(new)
    bad["$defs"]["CheckpointManifestV1"]["allOf"][0]["then"] = {"properties": {}}
    assert any(breaking for _, breaking in _classify(MANIFEST, old, bad))


def test_a_disjunct_keyed_on_another_field_is_breaking() -> None:
    old, new = _pair()
    bad = copy.deepcopy(new)
    for member in bad["$defs"]["CheckpointManifestV1"]["allOf"]:
        member["if"]["not"]["anyOf"][1] = {"required": ["anything_else"]}
    assert any(breaking for _, breaking in _classify(MANIFEST, old, bad))


def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(json.loads(CURRENT.read_text("utf-8")))


def _imported_doc() -> dict[str, Any]:
    from services.checkpoints import manifest as m

    return m.build(
        run_id="import-x",
        step=0,
        domain=None,
        signal_source=None,
        base_model="local:/d@abc",
        parent=None,
        optimizer=None,
        weights_sha256="a" * 64,
        imported_from={
            "source_kind": "local_directory",
            "source": "/d",
            "revision": None,
            "source_weights_sha256": "b" * 64,
        },
    )


def test_an_imported_manifest_validates_and_a_plain_null_signal_does_not() -> None:
    doc = _imported_doc()
    assert not list(_validator().iter_errors(doc))
    plain = {k: v for k, v in doc.items() if k != "imported_from"}
    assert list(_validator().iter_errors(plain)), "a null signal without imported_from must fail"
