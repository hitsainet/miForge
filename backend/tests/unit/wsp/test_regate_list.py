"""Feature 025 (FR-025.16; D17, D50; FTASKS 4.3): the re-gate list comes from the patch's
per-tensor hashes, and a parent with no recorded identity always needs the full gate.
Controls M9, M10."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wsp.fixture_bundle import make_lens_bundle
from wsp.lineage import regate
from wsp.weight_ops.patch import build_patch
from wsp.weight_ops.tensor import Tensor, from_array

IDENTITY = {
    "repo_id": "Fixture/Model",
    "revision": "a" * 40,
    "quantization": "BF16",
    "dtype": "BF16",
    "origin": "hub",
    "weights_sha256": None,
    "base": None,
    "commits_since_load": 0,
    "unrecorded": {},
}


def _patch(base: dict[str, Tensor], edits: dict[str, Tensor], sha: str) -> dict[str, Any]:
    built = build_patch(
        base,
        edits,
        bundle_base_sha256=sha,
        parent={"kind": "bundle", "ref": sha, "patch_sha256": None},
        parent_patch_sha256=None,
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-18T05:00:00Z",
    )
    assert built is not None
    return built.manifest


def _bumped(t: Tensor) -> Tensor:
    v = t.values64().astype(np.float32)
    v.flat[0] += np.float32(0.25)
    return from_array(v)


@pytest.fixture()
def lens(tmp_path: Path) -> Any:
    return make_lens_bundle(tmp_path / "b", kind="jlens_layers", weights_identity=IDENTITY)


def test_an_edited_layer_leaves_the_others_bit_identical(lens: Any) -> None:
    m = lens.manifest
    patch = _patch(
        lens.tensors, {"lens_layer.5": _bumped(lens.tensors["lens_layer.5"])}, m["bundle_sha256"]
    )
    out = regate(m, patch, {})
    assert out == {
        "bit_identical_layers": [2],
        "edited_layers": [5],
        "target_weights_identity": IDENTITY,
        "full_gate_required": False,
    }


def test_a_layer_whose_base_hash_disagrees_with_the_parent_is_not_identical(lens: Any) -> None:
    """The list is read from the hashes: a patch made against other bits for layer 2 (unchanged by
    the patch itself) does not leave the parent's layer 2 as it was."""
    m = lens.manifest
    patch = _patch(
        lens.tensors, {"lens_layer.5": _bumped(lens.tensors["lens_layer.5"])}, m["bundle_sha256"]
    )
    other = copy.deepcopy(patch)
    other["tensors"].append(
        {
            **next(t for t in patch["tensors"] if t["name"] == "lens_layer.5"),
            "name": "lens_layer.2",
            "base_sha256": "f" * 64,
            "edited_sha256": "f" * 64,
        }
    )
    assert regate(m, other, {})["bit_identical_layers"] == []


def test_a_named_layer_left_unchanged_by_its_hashes_is_identical(lens: Any) -> None:
    """A patch entry whose edited bits equal the parent's counts as identical, whatever the
    request or the patch's tensor list names."""
    m = lens.manifest
    patch = _patch(
        lens.tensors, {"lens_layer.5": _bumped(lens.tensors["lens_layer.5"])}, m["bundle_sha256"]
    )
    parent = {t["name"]: t["sha256"] for t in m["tensors"]}
    same = copy.deepcopy(patch)
    same["tensors"].append(
        {
            **same["tensors"][0],
            "name": "lens_layer.2",
            "base_sha256": parent["lens_layer.2"],
            "edited_sha256": parent["lens_layer.2"],
        }
    )
    assert regate(m, same, {})["bit_identical_layers"] == [2]


def test_a_parent_with_no_identity_needs_the_full_gate(tmp_path: Path) -> None:
    """D50."""
    fx = make_lens_bundle(tmp_path / "n", kind="jlens_layers", weights_identity=None)
    m = fx.manifest
    patch = _patch(
        fx.tensors, {"lens_layer.2": _bumped(fx.tensors["lens_layer.2"])}, m["bundle_sha256"]
    )
    out = regate(m, patch, {})
    assert out["full_gate_required"] is True
    assert out["target_weights_identity"] is None


def test_another_target_identity_needs_the_full_gate(lens: Any) -> None:
    m = lens.manifest
    patch = _patch(
        lens.tensors, {"lens_layer.2": _bumped(lens.tensors["lens_layer.2"])}, m["bundle_sha256"]
    )
    other = {**IDENTITY, "revision": "b" * 40}
    out = regate(m, patch, {"target_weights_identity": other})
    assert out["full_gate_required"] is True and out["target_weights_identity"] == other
    same = regate(m, patch, {"target_weights_identity": IDENTITY})
    assert same["full_gate_required"] is False


class _Session:
    """Answers ``document_of``'s two row reads; the rest is stubbed below."""

    def __init__(self, bundle: Any, candidate: Any) -> None:
        self.bundle, self.candidate = bundle, candidate

    def get(self, _model: Any, _key: Any) -> Any:
        return self.bundle

    def scalar(self, _query: Any) -> Any:
        return self.candidate


@pytest.mark.parametrize("kind", ["jlens_layers", "linear_probe"])
def test_the_run_document_carries_the_list_for_a_lens_candidate_only(
    lens: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The wiring: ``document_of`` reads the candidate's STORED patch and puts its re-gate list in
    the run document, once; a probe's document has no ``regate``."""
    from types import SimpleNamespace

    from wsp import evaluate, lineage, runs
    from wsp.weight_ops.patch import manifest_text

    m = lens.manifest
    patch = _patch(
        lens.tensors, {"lens_layer.5": _bumped(lens.tensors["lens_layer.5"])}, m["bundle_sha256"]
    )
    run_dir = tmp_path / "root" / "runs" / "wsp_abc"
    run_dir.mkdir(parents=True)
    (run_dir / lineage.STORED_PATCH_JSON).write_text(manifest_text(patch))
    (run_dir / lineage.STORED_PATCH_ARRAYS).write_bytes(b"")
    monkeypatch.setenv("WSP_BUNDLE_ROOT", str(tmp_path / "root"))
    from wsp.settings import get_wsp_settings

    get_wsp_settings.cache_clear()
    bundle = SimpleNamespace(bundle_kind=kind, manifest=m)
    candidate = SimpleNamespace(candidate_id="wspc_1", run_id="wsp_abc")
    run = SimpleNamespace(
        run_id="wsp_abc",
        bundle_sha256=m["bundle_sha256"],
        request={},
        program_sha256=None,
        status="completed",
        usage={},
    )
    monkeypatch.setattr(evaluate, "stored_verdict", lambda *_: None)
    monkeypatch.setattr(runs, "program_reruns", lambda *_: [])
    monkeypatch.setattr(lineage, "chain_shas", lambda *_: [])
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(runs, "run_document", lambda *a, **kw: calls.append(kw) or kw)
    evaluate.document_of(_Session(bundle, candidate), run)  # type: ignore[arg-type]
    get_wsp_settings.cache_clear()
    assert len(calls) == 1
    if kind == "jlens_layers":
        assert calls[0]["regate"] == regate(m, patch, {})
        assert calls[0]["regate"]["edited_layers"] == [5]
    else:
        assert calls[0]["regate"] is None


def test_run_document_puts_regate_only_when_given() -> None:
    from types import SimpleNamespace

    from wsp import runs

    row = SimpleNamespace(
        request={},
        usage={},
        bundle_sha256="0" * 64,
        approval_id=None,
        run_id="wsp_x",
        status="succeeded",
        created_at=None,
        request_sha256="1" * 64,
        caller_ref=None,
        boot_id=None,
        sensitivity_effective="public",
        forward_passes_used=0,
        stop_reason=None,
        outcome=None,
        failure=None,
        content_sha256=None,
        transcript_sha256=None,
        result_sha256=None,
        patch_sha256=None,
        program_sha256=None,
        style="session",
        provider_id="p",
        provider_version="1",
        submitted_check=None,
    )
    assert "regate" not in runs.run_document(row)  # type: ignore[arg-type]
    block = {
        "bit_identical_layers": [2],
        "edited_layers": [5],
        "target_weights_identity": None,
        "full_gate_required": True,
    }
    assert runs.run_document(row, regate=block)["regate"] == block  # type: ignore[arg-type]


def test_an_equal_identity_written_differently_needs_no_full_gate(lens: Any) -> None:
    """Review 025 R1 finding 6: identities compare under 024's rules, not dict equality. A null
    ``commits_since_load`` reads as 0 and FP16 is the unquantized class, so these are the
    parent's own weights."""
    m = lens.manifest
    patch = _patch(
        lens.tensors, {"lens_layer.2": _bumped(lens.tensors["lens_layer.2"])}, m["bundle_sha256"]
    )
    spelled = {**IDENTITY, "commits_since_load": None, "unrecorded": {"note": "other"}}
    assert spelled != IDENTITY
    assert regate(m, patch, {"target_weights_identity": spelled})["full_gate_required"] is False


def test_a_target_compare_cannot_check_needs_the_full_gate(lens: Any) -> None:
    """not_checked is never a match: a target whose identifying tier is null needs the full gate."""
    m = lens.manifest
    patch = _patch(
        lens.tensors, {"lens_layer.2": _bumped(lens.tensors["lens_layer.2"])}, m["bundle_sha256"]
    )
    out = regate(
        m,
        patch,
        {
            "target_weights_identity": {
                **IDENTITY,
                "origin": "instantiated",
                "unrecorded": {"origin": "instantiated"},
            }
        },
    )
    assert out["full_gate_required"] is True
