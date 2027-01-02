"""The worker's memory is provisioned once and agreed everywhere, and a bundle whose working set
does not fit is refused before its approval (production defect 2026-12-22).

Run ``wsp_348d81458817``, a Llama-3.1-8B J-Lens repair, was OOM-killed at the worker's 6 GiB limit
20 s after it started; only disk was checked. Three numbers must agree, read from the real files:
the worker container's ``resources.limits.memory`` in ``gitops/pilot/wsp-worker.yaml``,
``WSP_WORKER_MEMORY_BYTES`` in ``gitops/pilot/config.yaml`` and ``WSPSettings``' default.
"""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from tests.support.wsp_manifests import documents
from tests.unit.wsp.test_wsp_worker_work_volume import _pod, quantity
from wsp import capacity
from wsp.settings import WSPSettings
from wsp.weight_ops import lens as backend_lens
from wsp_worker import bundle as worker_bundle

GIB = 1024**3


def memory_limit() -> int:
    (container,) = _pod()["containers"]
    return quantity(container["resources"]["limits"]["memory"])


def config_value() -> int:
    (config,) = [d for d in documents("config.yaml") if d.get("kind") == "ConfigMap"]
    value = config["data"]["WSP_WORKER_MEMORY_BYTES"]
    assert isinstance(value, str) and value.isdigit(), f"bytes as a quoted integer, got {value!r}"
    return int(value)


def test_the_config_map_equals_the_container_limit() -> None:
    assert config_value() == memory_limit(), (
        "WSP_WORKER_MEMORY_BYTES (config.yaml) and the worker container's memory limit "
        "(wsp-worker.yaml) disagree: raise both together."
    )


def test_the_setting_default_equals_the_container_limit() -> None:
    assert WSPSettings.model_fields["wsp_worker_memory_bytes"].default == memory_limit()


def test_the_estimate_keeps_the_same_tensors_native_as_the_worker() -> None:
    from wsp.models import JLENS_KINDS

    assert capacity.NATIVE_ONLY == worker_bundle.NATIVE_ONLY
    assert tuple(capacity.LENS_KINDS) == tuple(JLENS_KINDS)


def test_a_probe_bundles_streamed_practice_is_not_counted() -> None:
    """The 35 GB phase-2 probe bundle (2026-11-20) ran under 6 GiB: its practice is streamed."""
    manifest = {
        "bundle_kind": "linear_probe",
        "tensors": [{"name": "weight", "shape": [4096], "dtype": "float32", "editable": True}],
        "practice": {"dtype": "float32"},
        "files": [{"role": "practice_activations", "bytes": 34_881_633_698}],
    }
    est = capacity.memory_estimate(manifest)
    assert est["practice"] == 0
    assert capacity.memory_refusal(manifest, WSPSettings(wsp_worker_memory_bytes=6 * GIB)) is None


def production_manifest() -> dict[str, Any]:
    """The bundle of run wsp_348d81458817 (Llama-3.1-8B, one-layer J-Lens repair), as shaped."""
    lens = [
        {"name": f"lens_layer.{n}", "shape": [4096, 4096], "dtype": "float16", "editable": True}
        for n in (16, 20, 24, 28)
    ]
    return {
        "bundle_kind": "jlens_layers",
        "tensors": [
            *lens,
            {
                "name": "unembedding",
                "shape": [128256, 4096],
                "dtype": "bfloat16",
                "editable": False,
            },
            {"name": "final_norm", "shape": [4096], "dtype": "float32", "editable": False},
        ],
        "practice": {"dtype": "float32", "tokens": 7194, "d_model": 4096},
        "files": [
            {"role": "heads", "bytes": 1_185_000_000},
            {"role": "practice_activations", "bytes": 7194 * 4 * 4096 * 4},
            {"role": "practice_final_residual", "bytes": 7194 * 4096 * 4},
            {"role": "practice_offsets", "bytes": 3_000},
        ],
    }


def test_the_production_bundle_fits_24gib_and_not_the_6gib_it_was_killed_at() -> None:
    manifest = production_manifest()
    est = capacity.memory_estimate(manifest)
    # The unembedding counts once, stored (1.05 GB), never widened.
    assert est["heads"] == 128256 * 4096 * 2 + 4 * 4096 * 4096 * 2 + 4096 * 4
    assert (
        est["widened"]
        == (capacity.WIDENED_COPIES * 4 * 4096 * 4096 + capacity.FIXED_COPIES * 4096) * 8
    )
    assert est["practice"] == (7194 * 4 * 4096 + 7194 * 4096) * (8 + 4)
    assert est["readout"] == (
        3 * backend_lens.VOCAB_CHUNK_BYTES + 8 * backend_lens.TOKEN_BLOCK_BYTES
    )
    assert est["total"] == sum(v for k, v in est.items() if k != "total")
    assert (
        capacity.memory_refusal(manifest, WSPSettings(wsp_worker_memory_bytes=memory_limit()))
        is None
    )
    found = capacity.memory_refusal(manifest, WSPSettings(wsp_worker_memory_bytes=6 * GIB))
    assert found is not None and found[0] == "wsp_bundle_too_large_for_worker_memory"
    assert str(est["total"]) in found[1] and "WSP_WORKER_MEMORY_BYTES=6442450944" in found[1]
    assert "wsp-worker.yaml" in found[1]


def test_an_editable_unembedding_is_counted_widened() -> None:
    manifest = production_manifest()
    for t in manifest["tensors"]:
        if t["name"] == "unembedding":
            t["editable"] = True
    est = capacity.memory_estimate(manifest)
    assert est["widened"] > capacity.WIDENED_COPIES * 128256 * 4096 * 8


def test_require_memory_raises_with_the_estimate_and_the_limit() -> None:
    settings = WSPSettings(wsp_worker_memory_bytes=6 * GIB)
    with pytest.raises(Refusal) as err:
        capacity.require_memory(production_manifest(), settings)
    assert err.value.code == "wsp_bundle_too_large_for_worker_memory"
    details = err.value.details or {}
    assert details["memory_limit_bytes"] == 6 * GIB
    assert details["estimate_bytes"] == capacity.memory_estimate(production_manifest())["total"]
    assert "fix" in details and details["setting"] == "WSP_WORKER_MEMORY_BYTES"
