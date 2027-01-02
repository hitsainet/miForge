"""Feature 034-B (FR-034.20, .22, .31, .32; FTID 4.1 [B]; FTASKS 11.1): the bundle contract's
barrier half. A real sealed ``barrier_probe`` manifest (the one fixture generator) validates for
each norm (``lse``, the only merge, D50b); the held-out role ``capability_text`` and the
optional label counts ``positives``/``negatives`` are admitted (counts only, never rows); the
sensitivity basis source ``barrier_floor`` is admitted; the WR-3 scan covers ``BarrierFn``; and
the pairing of bundle kind and function kind is the import's (``bundles.check_kind``), as for
the MLP kind.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tests.contract.test_wsp_schemas import LIBRARY_NAMES, _load, _validator

BUNDLE = "miforge-wsp-bundle-v1.json"


def barrier_document(tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    from wsp.fixture_bundle import make_barrier_bundle

    return copy.deepcopy(make_barrier_bundle(tmp_path, **kwargs).manifest)


def _errors(doc: dict[str, Any]) -> list[str]:
    return [e.message for e in _validator(BUNDLE).iter_errors(doc)]


@pytest.mark.parametrize("norm", ["none", "layernorm"])
def test_a_barrier_probe_bundle_validates(tmp_path: Path, norm: str) -> None:
    doc = barrier_document(tmp_path, norm=norm)
    assert doc["bundle_kind"] == "barrier_probe"
    assert doc["function"]["kind"] == "barrier_probe/v1"
    assert doc["function"]["barrier"]["merge"] == "lse"
    assert not _errors(doc)


def test_the_barrier_block_is_closed_and_bounded(tmp_path: Path) -> None:
    """An invented key, kappa 0, an unknown merge, a score other than max_violation and an empty
    barrier list are each refused by the contract itself."""
    base = barrier_document(tmp_path)
    breaks: list[tuple[str, Any]] = [
        ("invented", 1),
        ("kappa", 0),
        ("kappa", -1.0),
        ("merge", "mean"),
        ("merge", "min"),  # D50b (operator, 2026-12-28): lse is the only merge
        ("score", "max"),
        ("barriers", []),
        ("barriers", [""]),
        ("norm", "rms"),
    ]
    for key, value in breaks:
        doc = copy.deepcopy(base)
        doc["function"]["barrier"][key] = value
        assert _errors(doc), (key, value)


def test_k_has_no_ceiling_in_the_contract(tmp_path: Path) -> None:
    """D22: K >= 1 and no fixed ceiling; the bundle is bounded by bytes (FTDD 6.2)."""
    doc = barrier_document(tmp_path)
    doc["function"]["barrier"]["barriers"] = [str(k) for k in range(500)]
    assert not _errors(doc)
    schema = _load(BUNDLE)["$defs"]["BarrierFn"]["properties"]["barriers"]
    assert "maxItems" not in schema and schema["minItems"] == 1


def test_capability_text_is_a_held_out_role_and_unknown_roles_are_refused(
    tmp_path: Path,
) -> None:
    doc = barrier_document(tmp_path)
    capability = {**doc["heldout_ref"]["sets"][-1], "name": "capability", "role": "capability_text"}
    doc["heldout_ref"]["sets"].append(capability)
    assert not _errors(doc)
    doc["heldout_ref"]["sets"][-1]["role"] = "capability"
    assert _errors(doc)


def test_the_label_counts_are_optional_non_negative_integers(tmp_path: Path) -> None:
    doc = barrier_document(tmp_path)
    first = doc["heldout_ref"]["sets"][0]
    assert {"positives", "negatives"} <= set(first)
    for bad in (-1, 1.5, "3", None):
        broken = copy.deepcopy(doc)
        broken["heldout_ref"]["sets"][0]["positives"] = bad
        assert _errors(broken), bad
    # Absent on every set: still valid (every bundle sealed before the counts stays valid; the
    # import, not the contract, requires them on a barrier bundle).
    for s in doc["heldout_ref"]["sets"]:
        s.pop("positives"), s.pop("negatives")
    assert not _errors(doc)


def test_a_held_out_row_cannot_ride_beside_the_counts(tmp_path: Path) -> None:
    doc = barrier_document(tmp_path)
    doc["heldout_ref"]["sets"][0]["positive_rows"] = [0, 1, 2]
    assert _errors(doc)


@pytest.mark.parametrize("source", ["barrier_floor", "operator_mark", "midataworks"])
def test_the_barrier_floor_basis_source_is_admitted(tmp_path: Path, source: str) -> None:
    doc = barrier_document(tmp_path)
    doc["sensitivity"]["basis"] = [{"source": source, "value": "not_sensitive", "ref": None}]
    assert not _errors(doc)
    doc["sensitivity"]["basis"][0]["source"] = "barrier_ceiling"
    assert _errors(doc)


@pytest.mark.parametrize("planted", LIBRARY_NAMES)
def test_the_wr3_scan_covers_barrier_fn(tmp_path: Path, planted: str) -> None:
    """WR-3 over ``BarrierFn``: the schema text names no library, and a planted library name in
    the barrier block's enumerated fields, a tensor name or the function kind is refused."""
    schema = _load(BUNDLE)
    assert "BarrierFn" in schema["$defs"]
    assert planted not in json.dumps(schema["$defs"]["BarrierFn"]).lower()
    base = barrier_document(tmp_path)
    for field in ("activation", "merge", "norm", "tensor", "function"):
        doc = copy.deepcopy(base)
        if field in ("activation", "merge", "norm"):
            doc["function"]["barrier"][field] = planted
        elif field == "tensor":
            doc["tensors"][-1]["name"] = planted
        else:
            doc["function"]["kind"] = f"{planted}/v1"
        assert _errors(doc), field


def test_a_per_barrier_standardisation_name_is_refused_by_the_contract(tmp_path: Path) -> None:
    """REVIEW M2: one shared mean/std; ``barrier.0.mean`` is no name the contract admits."""
    doc = barrier_document(tmp_path)
    doc["tensors"][0]["name"] = "barrier.0.mean"
    assert _errors(doc)


def test_a_barrier_probe_with_another_function_kind_is_refused_at_check_kind(
    tmp_path: Path,
) -> None:
    from core import runtime_settings
    from core.errors import Refusal
    from wsp import bundles
    from wsp.settings import WSPSettings

    doc = barrier_document(tmp_path)
    doc["function"]["kind"] = "mlp_probe/v1"
    runtime_settings.apply({"wsp_barrier_enabled": True})
    try:
        with pytest.raises(Refusal) as caught:
            bundles.check_kind(doc, WSPSettings())
    finally:
        runtime_settings.reset()
    assert caught.value.code == "wsp_bundle_invalid"
    assert "barrier_probe/v1" in caught.value.message


@pytest.mark.parametrize("objective", ["fewer_false_fires", "more_coverage"])
def test_the_frozen_request_admits_the_two_objectives_only(objective: str) -> None:
    schema = _load("miforge-wsp-run-v1.json")
    prop = schema["$defs"]["FrozenRequest"]["properties"]["barrier_objective"]
    assert prop["enum"] == ["fewer_false_fires", "more_coverage"]
    assert objective in prop["enum"]
    assert "barrier_objective" not in schema["$defs"]["FrozenRequest"]["required"]


def test_lse_is_the_only_merge_in_both_contracts() -> None:
    """D50b (operator, 2026-12-28; review 034-B): ``min`` had no producer and was narrowed away
    before run schema revision 12 was first pushed, in the bundle's ``BarrierFn`` and the run
    verdict's ``BarrierBlock`` alike."""
    bundle = _load(BUNDLE)["$defs"]["BarrierFn"]["properties"]["merge"]
    run = _load("miforge-wsp-run-v1.json")["$defs"]["BarrierBlock"]["properties"]["merge"]
    assert bundle["enum"] == ["lse"]
    assert run["enum"] == ["lse"]
