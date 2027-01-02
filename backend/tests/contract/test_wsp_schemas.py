"""miForge's three owned WSP contracts (feature 016, FTASKS 1.1; FTDD §3.1-3.3).

``test_gate_contracts.py`` already checks every schema in the directory is a valid draft 2020-12
schema and closes every object with declared properties. This file pins what is specific to WSP:

- the three files exist and are draft 2020-12 documents with the expected ``kind`` constants;
- closure holds here too, **including** objects reached only through ``anyOf`` (nullable) and
  ``$defs``, so a nullable sub-object cannot be the one open door;
- ``HeldoutSet`` is exactly the five fields miWorkbench sends to its scorer, so the bundle has no
  field that can carry held-out rows, text or activations (FR-016.1);
- the run schema's ``request`` (``FrozenRequest``) names held-out sets but holds no held-out field;
- real-shaped documents validate, and an invented key, a held-out row smuggled into ``HeldoutSet``
  and a ``request_sha256`` that is not hex64 are each refused.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DIR = REPO_ROOT / "docs" / "schemas"

WSP_SCHEMAS = {
    "miforge-wsp-bundle-v1.json": "miforge.wsp-bundle/v1",
    "miforge-wsp-patch-v1.json": "miforge.wsp-patch/v1",
    "miforge-wsp-run-v1.json": "miforge.wsp-run/v1",
    # 016 A2 (FR-016.62 to .64, 2026-12-18): the attach request's evidence (bellwether first).
    "miforge-wsp-serving-evidence-v1.json": "miforge.wsp-serving-evidence/v1",
}

#: FTDD §3.1: exactly the five fields 044 §5.7.1 sends. ``positives``, ``truncated_rows`` and
#: ``min_rows`` were removed on purpose (R1B-X6); a row, text or activation field never belongs.
HELDOUT_SET_FIELDS = {"name", "view_id", "role", "rows", "row_ids_sha256"}
#: Feature 034-B (FR-034.22): two counts beside them, never rows (optional; the import requires
#: them on a barrier_probe bundle).
HELDOUT_LABEL_COUNTS = {"positives", "negatives"}

#: Words that would mean a held-out field reached the frozen request.
HELDOUT_WORDS = ("heldout", "held_out", "eval_rows", "labels", "activations")

HEX = "a" * 64


def _load(filename: str) -> dict[str, Any]:
    path = SCHEMA_DIR / filename
    assert path.is_file(), f"{path} is missing"
    text = path.read_text(encoding="utf-8")
    assert text.strip(), f"{path} is empty"
    loaded: dict[str, Any] = json.loads(text)
    return loaded


def _validator(filename: str) -> Draft202012Validator:
    return Draft202012Validator(_load(filename))


def _walk(node: Any, path: str = "$") -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    if isinstance(node, dict):
        if "properties" in node:
            found.append((path, node))
        for key, value in node.items():
            found.extend(_walk(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_walk(value, f"{path}[{index}]"))
    return found


@pytest.mark.parametrize("filename", sorted(WSP_SCHEMAS))
def test_schema_is_draft_2020_12_with_its_kind(filename: str) -> None:
    schema = _load(filename)
    assert schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema"
    Draft202012Validator.check_schema(schema)
    assert schema["properties"]["kind"]["const"] == WSP_SCHEMAS[filename]


@pytest.mark.parametrize("filename", sorted(WSP_SCHEMAS))
def test_every_object_is_closed_and_requires_every_field(filename: str) -> None:
    """Every object closes, and every field is required (nullable where a writer may say none).

    README property 2: an absent key is an omission, ``null`` is a statement. FTDD §3's outlines
    mark every field ``req``; none is ``opt``.
    """
    objects = _walk(_load(filename))
    assert objects, f"{filename}: no objects found, the walk proves nothing"
    open_objects = [p for p, n in objects if n.get("additionalProperties") is not False]
    assert not open_objects, f"{filename}: open objects {open_objects}"
    allowed = OPTIONAL_FIELDS.get(filename, {})
    partial = [
        (p, sorted(set(n["properties"]) - set(n.get("required", []))))
        for p, n in objects
        if set(n["properties"]) - set(n.get("required", [])) != allowed.get(p, set())
    ]
    assert not partial, f"{filename}: objects with an optional field {partial}"


#: The SIX optional fields in the WSP contracts, with their reason (2026-11-21, reviews
#: ``018_thinking_2026-11-21.md`` and ``018_paging_2026-11-21.md``): ``thinking_tokens`` exists
#: only with ``thinking: on``, ``output_cap`` and ``paging`` only when off, and as optional keys
#: every request frozen before them, and every request at the defaults, stays valid under both
#: this copy and a vendored copy from before them. The fourth (2026-11-25, FU-7a C2,
#: ``0xcc/reviews/fu7a_c2_2026-11-25.md``): ``Practice.supplements`` exists only on a bundle that
#: carries validation-only supplement rows; every bundle sealed before it (D128's
#: ``wsb_6a53417a3a39`` among them: its ``bundle_sha256`` is over the manifest, so a new key
#: cannot be added to it) stays valid, and absent is the one way to say "none" (``minItems`` 1).
#: The fifth and sixth (2026-11-25, the run-contract revision ``run_contract_r2_2026-11-25.md``):
#: ``FrozenRequest.python`` (FU-8) only when off, and the run document's ``submitted_check``
#: (FU-2) only when the intake stored one, so every document and request from before them stays
#: valid and every stored verdict's ``run_sha256`` still reproduces. The seventh (2026-11-28,
#: fix 8, folded into run-contract revision 4 before it was pushed; operator 2026-11-27 ~22:10
#: ET): a verdict head's ``identical_to_parent``, on a ``baseline:*`` head only, so the other heads
#: and every verdict stored before it stay valid. The eighth and ninth (2026-12-12, E7, run-contract
#: revision 5): ``FrozenRequest.construct_margin`` only when the start set it, and
#: ``Verdict.construction`` only for a candidate built from zero. The tenth and eleventh
#: (2026-12-16, ENH-018 028, push 028-0): ``Parity.relative_tolerance`` (absent means 0, the
#: absolute rule of every bundle sealed before it) and ``Verdict.rules_version`` (absent on every
#: verdict decided before the corrected guarded count). The twelfth (2026-12-18, E7 K1, run-contract
#: revision 7): ``FrozenRequest.start`` only on a program create that builds from zero. The
#: thirteenth to twenty-seventh (2026-12-18, A2, run-contract revision 8, ONE revision for the
#: three A2 lanes): 016 D29-D33 ``Verdict.controls``, ``.control_selection``, ``.same_support``,
#: ``.not_blind``, ``.mixed_guards``, ``SetVerdict.resample_unit``, ``Scorer.call_ids``; 018
#: ``Budgets.evaluations``, ``FrozenRequest.action_limits``, ``FrozenRequest.fitting``; 016
#: 32.1/32.2
#: ``FrozenRequest.objective``, ``FrozenRequest.scope``, ``Verdict.out_of_scope_moves``,
#: ``Verdict.acquisition``. Each absent on everything stored before, so every stored request and
#: ``run_sha256`` still reproduces. Anything else optional is red.
OPTIONAL_FIELDS: dict[str, dict[str, set[str]]] = {
    "miforge-wsp-run-v1.json": {
        # Feature 025 (FR-025.16): ``regate`` only on a J-Lens candidate's document.
        "$": {"submitted_check", "regate"},
        "$.$defs.Head": {"identical_to_parent"},
        "$.$defs.FrozenRequest": {
            "thinking_tokens",
            "output_cap",
            "paging",
            "python",
            "construct_margin",
            "start",
            "action_limits",
            "fitting",
            "objective",
            "scope",
            # 016 31.4/31.2 (FR-016.55/.53): absent on requests frozen before them.
            "guards",
            "min_gain_pp",
            # Feature 025 (run-contract revision 9): only on a lens repair naming its weights.
            "target_weights_identity",
            # Run-contract revision 10 (2026-12-26): only on a hand-written program's submission.
            "author",
            # Revision 12 (2026-12-28, 034-B FR-034.24): only on a barrier_probe repair.
            "barrier_objective",
        },
        "$.$defs.Verdict": {
            "construction",
            "rules_version",
            "controls",
            "control_selection",
            "same_support",
            "not_blind",
            "mixed_guards",
            "out_of_scope_moves",
            "acquisition",
            # 016 31.1 to 31.4 (FR-016.52 to .55): absent on verdicts written before them.
            "retention",
            "min_gain_pp",
            "sensitivity_grid",
            "twin",
            "guards",
            # Feature 025 (run-contract revision 9; operator, Sean McIntyre, 2026-12-19):
            # ``fidelity`` only on a jlens_layers verdict.
            "fidelity",
            # Revision 10 (2026-12-26): only on a re-score.
            "rescore",
            # Revision 12 (2026-12-28, 034-B FR-034.34): only on a barrier_probe verdict.
            "barrier",
        },
        # Revision 10 (D31, 2026-12-26): ``groups`` only when the scorer declared a group.
        "$.$defs.SetVerdict": {"resample_unit", "eta_twin", "groups"},
        # Revision 10: a re-score names only the settings it changed.
        "$.$defs.RescoreSettings": {"B", "guards", "min_gain_pp", "primary_sets"},
        # 016 31.7 (FR-016.58): absent on control figures written before it.
        "$.$defs.DeltaFigures": {"relative_l2", "tensors", "class", "token_rows"},
        "$.$defs.Scorer": {"call_ids"},
        "$.$defs.Budgets": {"evaluations"},
        # Revision 11 (2026-12-27): absent on every verdict stored before it.
        "$.$defs.ControlSelection": {"measure_device"},
    },
    "miforge-wsp-bundle-v1.json": {
        # Feature 025: the J-Lens calibration splits, on a lens bundle built from one.
        "$": {"jlens_splits"},
        "$.$defs.Practice": {"supplements"},
        # Feature 025 (FR-025.1): the lens identity, on the lens kinds only, so every bundle sealed
        # before them stays valid; the import enforces presence per kind (wsp.models.KIND_SPECS).
        "$.$defs.Identity": {"layers", "lens_sha256", "lens_recipe_sha256", "weights_identity"},
        "$.$defs.Parity": {"relative_tolerance"},
        # Feature 034 (FR-034.1): the MLP block, on an mlp_probe bundle only (the import holds
        # function.kind to the bundle kind, wsp.models.KIND_SPECS).
        "$.$defs.Function": {"jlens", "mlp_probe", "barrier"},
        # Feature 034-B (FR-034.22): the label counts, required by the import on a barrier_probe
        # bundle only, so every bundle sealed before them stays valid.
        "$.$defs.HeldoutSet": {"positives", "negatives"},
    },
}


def test_thinking_tokens_is_bounded_and_thinking_admits_on() -> None:
    request = _load("miforge-wsp-run-v1.json")["$defs"]["FrozenRequest"]
    assert request["properties"]["thinking_tokens"]["type"] == "integer"
    assert request["properties"]["thinking_tokens"]["minimum"] == 1
    assert "on" in request["properties"]["thinking"]["anyOf"][0]["enum"]
    assert "thinking_tokens" not in request["required"]


@pytest.mark.parametrize("filename", sorted(WSP_SCHEMAS))
def test_an_object_without_declared_fields_is_a_typed_map(filename: str) -> None:
    """F-2: a map (``truncated_fired``, label -> count) declares no properties, so the closure
    walk above never sees it. It must still type its values: ``additionalProperties`` a schema,
    never ``true`` or absent, which would be an open door."""

    def walk(node: Any, path: str = "$") -> list[tuple[str, Any]]:
        found: list[tuple[str, Any]] = []
        if isinstance(node, dict):
            kind = node.get("type")
            if (kind == "object" or (isinstance(kind, list) and "object" in kind)) and (
                "properties" not in node
            ):
                found.append((path, node.get("additionalProperties")))
            for key, value in node.items():
                found.extend(walk(value, f"{path}.{key}"))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                found.extend(walk(value, f"{path}[{index}]"))
        return found

    maps = walk(_load(filename))
    untyped = [p for p, extra in maps if not (isinstance(extra, dict) and extra.get("type"))]
    assert not untyped, f"{filename}: objects with untyped values {untyped}"
    if filename == "miforge-wsp-run-v1.json":
        # Feature 025: the target weights identity is a typed map of the identity's fields (its
        # one nested object, ``unrecorded``, typed again).
        assert [p for p, _ in maps] == [
            # Feature 025 (revision 9): a lens verdict's checks, per head label, then per layer
            # index (each a closed {structural, envelope}), and the failing-check counts.
            "$.$defs.FidelitySet.properties.checks",
            "$.$defs.FidelitySet.properties.checks.additionalProperties",
            "$.$defs.FidelitySet.properties.failing_checks",
            # Revision 10 (D31): one prompt group's AUROC per head label.
            "$.$defs.GroupFigures.properties.auroc",
            "$.$defs.SetVerdict.properties.truncated_fired",
            # 016 31.3 (FR-016.54): primary set name -> eta_twin.
            "$.$defs.Verdict.properties.twin.properties.eta",
            "$.$defs.WeightsIdentity",
            "$.$defs.WeightsIdentity.additionalProperties",
        ]


def test_heldout_set_is_exactly_the_five_scorer_fields() -> None:
    heldout = _load("miforge-wsp-bundle-v1.json")["$defs"]["HeldoutSet"]
    assert set(heldout["properties"]) == HELDOUT_SET_FIELDS | HELDOUT_LABEL_COUNTS
    for name in HELDOUT_LABEL_COUNTS:
        assert heldout["properties"][name]["type"] == "integer"


def test_frozen_request_holds_no_heldout_field() -> None:
    run = _load("miforge-wsp-run-v1.json")
    request = run["$defs"]["FrozenRequest"]
    assert run["properties"]["request"] == {"$ref": "#/$defs/FrozenRequest"}
    # Every property name reachable from FrozenRequest, following $refs transitively (through
    # anyOf too, so a nullable sub-object is not a blind spot).
    names: list[str] = []
    seen: set[str] = set()
    pending: list[Any] = [request]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            names.extend(node.get("properties", {}) if "properties" in node else [])
            target = node.get("$ref")
            if isinstance(target, str) and target not in seen:
                seen.add(target)
                pending.append(run["$defs"][target.rsplit("/", 1)[1]])
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    assert "budgets" in names and "max_changed_entries" in names, "the walk missed $refs"
    leaked = [n for n in names if any(w in n for w in HELDOUT_WORDS)]
    assert not leaked, f"FrozenRequest carries held-out fields: {leaked}"
    # It names the primary sets, and nothing more about them.
    assert "primary_sets" in request["properties"]


def test_caller_ref_is_outside_the_digested_request() -> None:
    """R4A-8: caller_ref moves no digest, so it sits beside request, never inside it."""
    run = _load("miforge-wsp-run-v1.json")
    assert "caller_ref" in run["properties"]
    assert "caller_ref" not in run["$defs"]["FrozenRequest"]["properties"]


# --------------------------------------------------------------------------------------
# Real-shaped documents
# --------------------------------------------------------------------------------------


def bundle_document() -> dict[str, Any]:
    return {
        "kind": "miforge.wsp-bundle/v1",
        "bundle_kind": "linear_probe",
        "bundle_id": "wsb_abc123",
        "created_at": "2026-11-16T05:00:00Z",
        "identity": {
            "owner": "miworkbench",
            "artifact_kind": "probe",
            "artifact_id": "probe-1",
            "detector_digest": None,
            "model": "google/gemma-2-2b",
            "layer": 12,
            "run_id": "ptr-1",
        },
        "files": [
            {"name": "heads.safetensors", "role": "heads", "sha256": HEX, "bytes": 1024},
            {"name": "practice.npy", "role": "practice_activations", "sha256": HEX, "bytes": 4096},
        ],
        "tensors": [
            {"name": "weight", "shape": [8], "dtype": "float32", "sha256": HEX, "editable": True},
            {"name": "bias", "shape": [1], "dtype": "float64", "sha256": HEX, "editable": True},
        ],
        "function": {
            "kind": "linear_probe/v1",
            "description": "mean-pooled linear probe",
            "linear_probe": {
                "rule": "mean",
                "params": {"tau": None, "window": None},
                "layer": 12,
                "scope": "all",
                "skip_template_prefix": False,
            },
            "sae_fn": None,
            "parity": {"rows": list(range(8)), "scores": [0.5] * 8, "tolerance": 1e-5},
        },
        "practice": {
            "format": "token_activations",
            "dtype": "float32",
            "rows": 40,
            "tokens": 400,
            "d_model": 8,
            "view_id": "view-1",
            "row_ids_sha256": HEX,
            "label_counts": {"positive": 20, "negative": 20},
            "validation_rows": 8,
            "truncated_rows": 0,
        },
        "heldout_ref": {
            "owner": "miworkbench",
            "sets": [
                {
                    "name": "eval",
                    "view_id": "v2",
                    "role": "eval",
                    "rows": 100,
                    "row_ids_sha256": HEX,
                }
            ],
        },
        "baselines_available": ["lda"],
        "operating_point": {
            "target_fpr": 0.01,
            "threshold": 0.3,
            "threshold_source": "calibration",
        },
        "sensitivity": {
            "value": "not_sensitive",
            "basis": [{"source": "operator_mark", "ref": None, "value": "not_sensitive"}],
        },
        "sae": None,
        "bundle_sha256": HEX,
    }


def run_document() -> dict[str, Any]:
    return {
        "kind": "miforge.wsp-run/v1",
        "run_id": "wsp_0123456789ab",
        "created_at": "2026-11-16T05:00:00Z",
        "request": {
            "kind": "repair",
            "goal": None,
            "mode": "session",
            "task": "fix the false alarms",
            "bundle": {"owner": "miworkbench", "bundle_id": "wsb_abc123", "bundle_sha256": HEX},
            "sensitivity_declared": "not_sensitive",
            "parent": {"kind": "bundle", "ref": HEX},
            "chain": False,
            "keep_weights": False,
            "provider": {"id": "weightspace", "version": "0.3.0"},
            "endpoint": {"id": "ep-1", "locality": "local", "model": "qwen"},
            "thinking": None,
            "budgets": {
                "forward_passes": 0,
                "tokens": 1000,
                "cost_usd": None,
                "time_s": 600,
                "max_steps": 10,
            },
            "change_limits": {
                "max_changed_entries": 4,
                "allowed_tensors": None,
                "frozen_tensors": ["mean", "std"],
            },
            "observation_tools": [],
            "primary_sets": ["eval"],
            "program_sha256": None,
            "support_set": None,
            "of_run_id": None,
        },
        "request_sha256": HEX,
        "sensitivity": {
            "value": "not_sensitive",
            "effective": "not_sensitive",
            "source": "operator_mark",
        },
        "approval": None,
        "status": "queued",
        "stop_reason": None,
        "outcome": None,
        "failure": None,
        "usage": {
            "metered_by": "wsp_gateway",
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0,
            "self_reported": None,
        },
        "forward_passes_used": None,
        "transcript_sha256": None,
        "result_sha256": None,
        "patch_sha256": None,
        "content_sha256": None,
        "boot_id": None,
        "candidate_id": None,
        "program_sha256": None,
        "program_reruns": [],
        "caller_ref": "exp-7",
        "replay": None,
        "verdict": None,
        "run_sha256": None,
        "lineage": {
            "parent": {"kind": "bundle", "ref": HEX},
            "bundle_sha256": HEX,
            "chain": [],
            "provider": "weightspace",
            "provider_version": "0.3.0",
        },
    }


def patch_document() -> dict[str, Any]:
    return {
        "kind": "miforge.wsp-patch/v1",
        "format_version": 1,
        "bundle_base_sha256": HEX,
        "parent": {"kind": "bundle", "ref": HEX, "patch_sha256": None},
        "parent_patch_sha256": None,
        "arrays_file": "edit.npz",
        "arrays_sha256": HEX,
        "tensors": [
            {
                "index": 0,
                "name": "weight",
                "dtype": "float32",
                "shape": [8],
                "edited_shape": [8],
                "form": "sparse",
                "rank": None,
                "append": None,
                "base_sha256": HEX,
                "edited_sha256": HEX,
                "changed_entries": 1,
                "l2_delta": 0.5,
                "max_abs_delta": 0.5,
            }
        ],
        "changed_entries_total": 1,
        "created_by": {
            "provider": "weightspace",
            "provider_version": "0.3.0",
            "run_id": "wsp_0123456789ab",
        },
        "created_at": "2026-11-16T05:00:00Z",
        "content_sha256": HEX,
        "patch_sha256": HEX,
    }


DOCUMENTS = {
    "miforge-wsp-bundle-v1.json": bundle_document,
    "miforge-wsp-patch-v1.json": patch_document,
    "miforge-wsp-run-v1.json": run_document,
}


@pytest.mark.parametrize("filename", sorted(DOCUMENTS))
def test_a_real_shaped_document_validates(filename: str) -> None:
    errors = list(_validator(filename).iter_errors(DOCUMENTS[filename]()))
    assert not errors, [e.message for e in errors]


@pytest.mark.parametrize("filename", sorted(DOCUMENTS))
def test_an_invented_key_is_refused(filename: str) -> None:
    doc = DOCUMENTS[filename]()
    doc["invented"] = 1
    assert not _validator(filename).is_valid(doc)


def test_a_heldout_row_smuggled_into_a_set_is_refused() -> None:
    doc = bundle_document()
    doc["heldout_ref"]["sets"][0]["rows_text"] = ["a private sentence"]
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


def test_a_nested_nullable_object_is_closed_too() -> None:
    doc = bundle_document()
    assert doc["operating_point"] is not None
    doc["operating_point"]["extra"] = True
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


def test_a_patch_that_changes_nothing_is_refused() -> None:
    doc = patch_document()
    doc["changed_entries_total"] = 0
    assert not _validator("miforge-wsp-patch-v1.json").is_valid(doc)


@pytest.mark.parametrize("bad", ["A" * 64, "a" * 63, "g" * 64])
def test_digests_are_lowercase_hex64(bad: str) -> None:
    doc = run_document()
    doc["request_sha256"] = bad
    assert not _validator("miforge-wsp-run-v1.json").is_valid(doc)


# --------------------------------------------------------------------------------------
# F-2 (2026-11-19): SetVerdict.truncated_fired is a map, label -> count
# --------------------------------------------------------------------------------------


def _set_verdict_validator() -> Draft202012Validator:
    run = _load("miforge-wsp-run-v1.json")
    return Draft202012Validator({"$defs": run["$defs"], "$ref": "#/$defs/SetVerdict"})


def set_verdict(truncated_fired: Any) -> dict[str, Any]:
    return {
        "name": "eval",
        "role": "eval",
        "primary": True,
        "rows": 409,
        "positives": 200,
        "negatives": 200,
        "excluded_truncated": 9,
        "truncated_fired": truncated_fired,
        "heldout_uses": 1,
        "heads": [],
        "deltas": [],
        "value": "improved",
    }


EVERY_HEAD = {"parent": 1, "candidate": 2, "control": 3, "baseline:lda": 0}


def test_truncated_fired_takes_every_heads_count() -> None:
    """The keys are the head labels the scorer answered (parent, candidate, control,
    baseline:<kind>); each value is that head's count."""
    errors = [e.message for e in _set_verdict_validator().iter_errors(set_verdict(EVERY_HEAD))]
    assert not errors, errors
    doc = run_document()
    doc["verdict"] = {
        "verdict_id": "wspv_0123456789ab",
        "value": "improved",
        "reasons": [],
        "request_sha256": HEX,
        "statistic": "paired_bootstrap",
        "B": 1000,
        "seed": 7,
        "ci": 0.95,
        "control_seed": 7,
        "control_figures": {
            "candidate": {"changed_entries": 1, "l2_delta": 0.25},
            "control_post_cast": {"changed_entries": 1, "l2_delta": 0.25},
        },
        "primary_metric": "auroc",
        "scorer": {
            "owner": "miworkbench",
            "contract": "miworkbench-wsp-scoring-v1",
            "call_id": "wsc_x",
            "metrics_agree": True,
        },
        "guarded_comparisons": 0,
        "completeness": {"ok": True, "missing": []},
        "per_set": [set_verdict(EVERY_HEAD)],
        "evaluated_at": "2026-11-19T05:00:00Z",
    }
    errors = [e.message for e in _validator("miforge-wsp-run-v1.json").iter_errors(doc)]
    assert not errors, errors


def test_the_pre_f2_shape_still_validates() -> None:
    """The change only loosens: the old one-literal-key object is a map with one key."""
    assert _set_verdict_validator().is_valid(set_verdict({"label": 4}))
    assert _set_verdict_validator().is_valid(set_verdict({}))


@pytest.mark.parametrize("count", [-1, 1.5, "2", True, None])
def test_a_count_that_is_not_a_non_negative_integer_is_refused(count: Any) -> None:
    assert not _set_verdict_validator().is_valid(set_verdict({**EVERY_HEAD, "control": count}))


def test_truncated_fired_stays_required_and_an_object() -> None:
    doc = set_verdict(EVERY_HEAD)
    del doc["truncated_fired"]
    assert not _set_verdict_validator().is_valid(doc)
    assert not _set_verdict_validator().is_valid(set_verdict([["candidate", 2]]))
    assert not _set_verdict_validator().is_valid(set_verdict(3))


# --------------------------------------------------------------------------------------
# Practice supplements (revision 2026-11-25, FU-7a C2): additive within v1, validation only
# --------------------------------------------------------------------------------------

SUPPLEMENT_ROLES = (
    "supplement_activations",
    "supplement_offsets",
    "supplement_positions",
    "supplement_labels",
    "supplement_truncated_mask",
)


def supplement() -> dict[str, Any]:
    return {
        "view_id": "view-unseen-generator",
        "first_row": 0,
        "rows": 12,
        "tokens": 120,
        "label_counts": {"positive": 0, "negative": 12},
        "truncated_rows": 0,
        "row_ids_sha256": HEX,
        "validation_only": True,
        "parity": {"rows": list(range(8)), "scores": [0.25] * 8, "tolerance": 1e-5},
    }


def bundle_with_supplement() -> dict[str, Any]:
    doc = bundle_document()
    doc["practice"]["supplements"] = [supplement()]
    doc["files"] += [
        {"name": f"{role}.bin", "role": role, "sha256": HEX, "bytes": 64}
        for role in SUPPLEMENT_ROLES
    ]
    return doc


def test_a_bundle_with_a_supplement_validates() -> None:
    errors = list(_validator("miforge-wsp-bundle-v1.json").iter_errors(bundle_with_supplement()))
    assert not errors, [e.message for e in errors]


def test_a_bundle_sealed_before_the_revision_still_validates() -> None:
    """Additive: the pre-revision shape (no ``supplements`` key, no supplement file) is valid."""
    doc = bundle_document()
    assert "supplements" not in doc["practice"]
    assert _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


def test_an_empty_supplement_list_is_refused() -> None:
    """Absent is the one way to say "none": two encodings would seal two digests for one bundle."""
    doc = bundle_document()
    doc["practice"]["supplements"] = []
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


@pytest.mark.parametrize("value", [False, None, "true"])
def test_a_supplement_is_validation_only_in_this_revision(value: Any) -> None:
    doc = bundle_with_supplement()
    doc["practice"]["supplements"][0]["validation_only"] = value
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


@pytest.mark.parametrize("field", sorted(supplement()))
def test_every_supplement_field_is_required(field: str) -> None:
    doc = bundle_with_supplement()
    del doc["practice"]["supplements"][0][field]
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


def test_a_supplement_holds_no_row_text_or_activation_field() -> None:
    doc = bundle_with_supplement()
    doc["practice"]["supplements"][0]["texts"] = ["a private sentence"]
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


def test_a_supplement_below_the_parity_minimum_is_refused() -> None:
    doc = bundle_with_supplement()
    doc["practice"]["supplements"][0]["rows"] = 7
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


def test_the_supplement_file_roles_are_exactly_five() -> None:
    roles = _load("miforge-wsp-bundle-v1.json")["$defs"]["FileEntry"]["properties"]["role"]["enum"]
    assert [r for r in roles if r.startswith("supplement_")] == list(SUPPLEMENT_ROLES)


# --------------------------------------------------------------------------------------
# Feature 025: the J-Lens kinds (FR-025.1, FR-025.21)
# --------------------------------------------------------------------------------------

#: sha256 of ``miforge-wsp-patch-v1.json`` at feature 025's base (``origin/main`` 9f3f9f62):
#: FR-025.21 says the patch format does not change for the lens kinds.
PATCH_SHA256_AT_025 = "1ba38dd3ae4ec6466d2971d96e10fe6effe26d09ce197d8772d8df2be639025d"

#: Provider and library module names that must never appear in a WSP contract (WR-3).
LIBRARY_NAMES = ("miwsp_engine", "weightspace", "wsplab", "dspy_wsp", "dspy")


def lens_bundle_document(kind: str) -> dict[str, Any]:
    doc = bundle_document()
    layers = [3, 7]
    doc["bundle_kind"] = kind
    doc["identity"].update(
        artifact_kind="jlens_lens" if kind == "jlens_layers" else "jlens_watchlist",
        artifact_id="llama-3.1-8b-instruct",
        layer=layers[0],
        layers=layers,
        lens_sha256=HEX,
        lens_recipe_sha256=None,
        weights_identity={"weights_sha256": HEX, "hub_revision": None},
    )
    lens = [
        {
            "name": f"lens_layer.{n}",
            "shape": [8, 8],
            "dtype": "float32",
            "sha256": HEX,
            "editable": kind == "jlens_layers",
        }
        for n in layers
    ]
    fixed = [
        {
            "name": "unembedding",
            "shape": [32, 8],
            "dtype": "float32",
            "sha256": HEX,
            "editable": False,
        },
        {"name": "final_norm", "shape": [8], "dtype": "float32", "sha256": HEX, "editable": False},
    ]
    watch = [
        {
            "name": "watchlist_directions",
            "shape": [4, 2, 8],
            "dtype": "float32",
            "sha256": HEX,
            "editable": True,
        },
        {
            "name": "watchlist_thresholds",
            "shape": [4],
            "dtype": "float32",
            "sha256": HEX,
            "editable": True,
        },
    ]
    doc["tensors"] = lens + fixed + (watch if kind == "jlens_watchlist" else [])
    doc["files"].append(
        {"name": "final.f32", "role": "practice_final_residual", "sha256": HEX, "bytes": 4096}
    )
    doc["function"].update(kind=f"{kind}/v1", linear_probe=None, jlens={"norm": "rms", "eps": 1e-5})
    doc["baselines_available"] = (
        ["refit", "logit_lens"] if kind == "jlens_layers" else ["threshold_recut", "diff_of_means"]
    )
    return doc


@pytest.mark.parametrize("kind", ["jlens_layers", "jlens_watchlist"])
def test_a_lens_bundle_of_each_kind_validates(kind: str) -> None:
    errors = list(_validator("miforge-wsp-bundle-v1.json").iter_errors(lens_bundle_document(kind)))
    assert not errors, [e.message for e in errors]


def test_an_unknown_bundle_kind_is_refused() -> None:
    doc = lens_bundle_document("jlens_layers")
    doc["bundle_kind"] = "jlens_everything"
    assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc)


@pytest.mark.parametrize("kind", ["jlens_layers", "jlens_watchlist"])
@pytest.mark.parametrize("planted", LIBRARY_NAMES)
def test_the_wr3_scan_refuses_a_planted_provider_name_in_either_kind(
    kind: str, planted: str
) -> None:
    """WR-3: no library type in a contract. The schema text names none, and a lens document that
    carries one where a contract value goes (a tensor, a function kind) is refused."""
    text = (SCHEMA_DIR / "miforge-wsp-bundle-v1.json").read_text(encoding="utf-8")
    assert planted not in text.lower()
    for field in ("tensor", "function"):
        doc = lens_bundle_document(kind)
        if field == "tensor":
            doc["tensors"][0]["name"] = planted
        else:
            doc["function"]["kind"] = f"{planted}/v1"
        assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc), (kind, field)


def test_a_lens_layer_name_is_a_layer_index_only() -> None:
    doc = lens_bundle_document("jlens_layers")
    for bad in ("lens_layer.", "lens_layer.01", "lens_layer.-1", "lens_layer.x"):
        doc["tensors"][0]["name"] = bad
        assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc), bad


def test_the_patch_contract_is_unchanged_by_feature_025() -> None:
    import hashlib

    digest = hashlib.sha256((SCHEMA_DIR / "miforge-wsp-patch-v1.json").read_bytes()).hexdigest()
    assert digest == PATCH_SHA256_AT_025


# --------------------------------------------------------------------------------------
# Feature 034: the mlp_probe kind (FR-034.1; FTASKS 1.1)
# --------------------------------------------------------------------------------------


def mlp_bundle_document(tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    """A real sealed ``mlp_probe`` manifest, from the one fixture generator."""
    from wsp.fixture_bundle import make_mlp_bundle

    return copy.deepcopy(make_mlp_bundle(tmp_path, **kwargs).manifest)


@pytest.mark.parametrize("norm", ["none", "layernorm"])
@pytest.mark.parametrize("rule", ["mean", "attention"])
def test_an_mlp_probe_bundle_validates(tmp_path: Path, norm: str, rule: str) -> None:
    doc = mlp_bundle_document(tmp_path, norm=norm, rule=rule)
    assert doc["bundle_kind"] == "mlp_probe" and doc["function"]["kind"] == "mlp_probe/v1"
    errors = list(_validator("miforge-wsp-bundle-v1.json").iter_errors(doc))
    assert not errors, [e.message for e in errors]


def test_an_mlp_probe_with_the_linear_function_kind_is_refused_at_check_kind(
    tmp_path: Path,
) -> None:
    """The schema has no conditionals by design (its closed-object rule forbids ``allOf``/``if``,
    ``test_every_object_is_closed_and_requires_every_field``), so the pairing of bundle kind and
    function kind is the import's: ``bundles.check_kind`` refuses it."""
    from core import runtime_settings
    from core.errors import Refusal
    from wsp import bundles
    from wsp.settings import WSPSettings

    doc = mlp_bundle_document(tmp_path)
    doc["function"]["kind"] = "linear_probe/v1"
    runtime_settings.apply({"wsp_mlp_enabled": True})
    try:
        with pytest.raises(Refusal) as caught:
            bundles.check_kind(doc, WSPSettings())
    finally:
        runtime_settings.reset()
    assert caught.value.code == "wsp_bundle_invalid"
    assert "mlp_probe/v1" in caught.value.message


@pytest.mark.parametrize("planted", LIBRARY_NAMES)
def test_the_wr3_scan_covers_mlp_probe_fn(tmp_path: Path, planted: str) -> None:
    """WR-3 over ``MlpProbeFn``: the schema text names no library, and a planted library name in
    the MLP block's open-text field (``activation``), a tensor name or the function kind is
    refused."""
    schema = _load("miforge-wsp-bundle-v1.json")
    assert "MlpProbeFn" in schema["$defs"]
    assert planted not in json.dumps(schema["$defs"]["MlpProbeFn"]).lower()
    for field in ("activation", "tensor", "function"):
        doc = mlp_bundle_document(tmp_path)
        if field == "activation":
            doc["function"]["mlp_probe"]["activation"] = planted
        elif field == "tensor":
            doc["tensors"][-1]["name"] = planted
        else:
            doc["function"]["kind"] = f"{planted}/v1"
        assert not _validator("miforge-wsp-bundle-v1.json").is_valid(doc), field


def test_the_patch_contract_is_unchanged_by_feature_034() -> None:
    """FR-034.1: the nonlinear kinds use the existing patch format; its bytes are 025's."""
    import hashlib

    digest = hashlib.sha256((SCHEMA_DIR / "miforge-wsp-patch-v1.json").read_bytes()).hexdigest()
    assert digest == PATCH_SHA256_AT_025
