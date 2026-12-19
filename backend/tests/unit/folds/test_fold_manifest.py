"""FR-026.7 schema cases (NC M17): a fold validates; nulls without ``applied_patch`` fail; a
manifest written before the change still validates; the frontend copy names ``applied_patch``."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from core.errors import Refusal
from services.checkpoints import manifest

REPO = Path(__file__).resolve().parents[4]

BEFORE = {
    "kind": "miforge.checkpoint-manifest",
    "schema_version": "1",
    "run_id": "r",
    "step": 1,
    "domain": None,
    "signal_source": "corpus",
    "parent": None,
    "base_model": "m",
    "optimizer": {"name": "adamw", "state": "fresh"},
    "weights_sha256": "0" * 64,
    "selector_hash": None,
    "grader_hash": None,
    "test": None,
    "retention": None,
    "merged_adapter": None,
    "created_at": "2026-12-18T00:00:00Z",
    "name": "m:r:step-1",
}
PATCH = {
    "patch_sha256": "1" * 64,
    "provider": "miforge-fold",
    "provider_version": "026.1",
    "checkpoint_sha256": "0" * 64,
    "verdict": None,
    "role": "fold",
    "intervention": {
        "lens_sha256": "2" * 64,
        "gate": {"decision": "go", "record_digest": "3" * 64, "decided_at": None},
        "primitive": "projective_ablation",
        "directions_sha256": "4" * 64,
        "layer_scope": {"kind": "write", "layers": [0]},
        "intervention_record_id": "rec",
        "profile_id": "jp_1",
        "profile_sha256": "5" * 64,
    },
}


def _fold() -> dict:  # type: ignore[type-arg]
    doc = copy.deepcopy(BEFORE)
    doc.update(signal_source=None, optimizer=None, applied_patch=copy.deepcopy(PATCH))
    return doc


def test_a_pre_change_manifest_still_validates() -> None:
    manifest.validate(BEFORE)


def test_a_fold_validates() -> None:
    manifest.validate(_fold())


@pytest.mark.parametrize("field", ["signal_source", "optimizer"])
@pytest.mark.parametrize("patch", ["absent", "null"])
def test_a_null_without_applied_patch_fails(field: str, patch: str) -> None:
    doc = copy.deepcopy(BEFORE)
    doc[field] = None
    if patch == "null":
        doc["applied_patch"] = None
    with pytest.raises(Refusal):
        manifest.validate(doc)


def test_a_gate_other_than_go_does_not_validate() -> None:
    doc = _fold()
    doc["applied_patch"]["intervention"]["gate"]["decision"] = "go_at_larger_scale"
    with pytest.raises(Refusal):
        manifest.validate(doc)


def test_build_requires_signal_source_without_a_patch() -> None:
    kw = {k: v for k, v in BEFORE.items() if k not in ("kind", "schema_version", "name")}
    kw["signal_source"] = None
    with pytest.raises(Refusal) as err:
        manifest.build(**kw)
    assert err.value.code == "save_refused_missing_field"


def test_build_writes_applied_patch_verbatim() -> None:
    kw = {k: v for k, v in BEFORE.items() if k not in ("kind", "schema_version", "name")}
    kw.update(signal_source=None, optimizer=None, applied_patch=PATCH)
    assert manifest.build(**kw)["applied_patch"] == PATCH


def test_the_frontend_copy_names_applied_patch() -> None:
    schema = json.loads((REPO / "docs/schemas/checkpoint-manifest-v1.json").read_text())
    props = set(schema["$defs"]["CheckpointManifestV1"]["properties"])
    text = (REPO / "frontend/src/types/manifest.ts").read_text()
    assert "applied_patch" in props and "'applied_patch'" in text


def test_a_null_source_beside_a_non_fold_patch_fails() -> None:
    """R1 item 8: the index's CHECK admits a null ``signal_source`` only beside a fold id, so the
    schema admits it only beside ``applied_patch.provider == "miforge-fold"``."""
    doc = _fold()
    doc["applied_patch"]["provider"] = "miwsp_engine"
    with pytest.raises(Refusal):
        manifest.validate(doc)
    kw = {k: v for k, v in BEFORE.items() if k not in ("kind", "schema_version", "name")}
    kw.update(signal_source=None, optimizer=None, applied_patch={**PATCH, "provider": "x"})
    with pytest.raises(Refusal):
        manifest.build(**kw)
