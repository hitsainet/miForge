"""Feature 034 (FTDD §12, the latent ``edit_size.tensor_class`` read): a tensor's class comes from
the kind table ``edit_size.CLASS_BY_KIND``. An MLP head's last layer is its ``output``; its hidden
layers, their norms and the attention query are ``internal``. A linear probe is unchanged.
034-B: each barrier sub-head's last layer is ``output``; the shared standardisation, hidden layers
and norms are ``internal``. No per-tensor ``role`` is read (the schema's ``TensorEntry`` is closed
and has none)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wsp import edit_size
from wsp.fixture_bundle import make_barrier_bundle, make_bundle, make_mlp_bundle
from wsp.weight_ops.tensor import from_array


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("layers.2.weight", "output"),
        ("layers.2.bias", "output"),
        ("layers.0.weight", "internal"),
        ("layers.1.bias", "internal"),
        ("layers.0.norm.weight", "internal"),
        ("attention_query", "internal"),
    ],
)
def test_an_mlp_heads_last_layer_is_output_and_the_rest_internal(
    tmp_path: Path, name: str, expected: str
) -> None:
    fb = make_mlp_bundle(tmp_path, norm="layernorm", rule="attention")
    assert edit_size.tensor_class(fb.manifest, name) == expected


def test_a_linear_probe_is_output(tmp_path: Path) -> None:
    fb = make_bundle(tmp_path)
    assert edit_size.tensor_class(fb.manifest, "weight") == "output"
    assert edit_size.tensor_class({"function": {"kind": "sae/v1"}}, "W_enc") == "internal"


def test_an_edit_to_both_layers_reads_both(tmp_path: Path) -> None:
    fb = make_mlp_bundle(tmp_path)
    after = {}
    for name in ("layers.0.weight", "layers.2.bias"):
        v = fb.tensors[name].values64().astype(np.float32)
        v.reshape(-1)[0] += np.float32(0.25)
        after[name] = from_array(v)
    sized = edit_size.size(fb.tensors, after, fb.manifest)
    assert {t["name"]: t["class"] for t in sized["tensors"]} == {
        "layers.0.weight": "internal",
        "layers.2.bias": "output",
    }
    assert sized["class"] == "both"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("barrier.0.layers.2.weight", "output"),
        ("barrier.2.layers.2.bias", "output"),
        ("barrier.1.layers.0.weight", "internal"),
        ("barrier.1.layers.1.bias", "internal"),
        ("barrier.2.layers.0.norm.weight", "internal"),
        ("barrier.0.layers.1.norm.bias", "internal"),
        ("mean", "internal"),
        ("std", "internal"),
    ],
)
def test_each_barrier_sub_heads_last_layer_is_output_and_the_rest_internal(
    tmp_path: Path, name: str, expected: str
) -> None:
    fb = make_barrier_bundle(tmp_path, k=3, widths=(6, 4), norm="layernorm")
    assert name in fb.tensors
    assert edit_size.tensor_class(fb.manifest, name) == expected


def test_the_barrier_last_layer_follows_the_heads_depth(tmp_path: Path) -> None:
    """One hidden layer: ``layers.1`` is the last, ``layers.0`` hidden; read from the names."""
    fb = make_barrier_bundle(tmp_path, k=2, widths=(3,), norm="none")
    assert "barrier.1.layers.2.weight" not in fb.tensors
    assert edit_size.tensor_class(fb.manifest, "barrier.1.layers.1.weight") == "output"
    assert edit_size.tensor_class(fb.manifest, "barrier.1.layers.0.weight") == "internal"


def test_a_role_on_a_tensor_entry_is_not_read(tmp_path: Path) -> None:
    """The bundle schema forbids ``role`` on a tensor entry; a manifest carrying one anyway
    (never a stored bundle) is classed by its kind, not by the stray field."""
    fb = make_bundle(tmp_path)
    tensors = [{**e, "role": "internal"} for e in fb.manifest["tensors"]]
    planted = {**fb.manifest, "tensors": tensors}
    assert edit_size.tensor_class(planted, "weight") == "output"
    mlp = make_mlp_bundle(tmp_path / "mlp")
    mlp_tensors = [{**e, "role": "output"} for e in mlp.manifest["tensors"]]
    assert edit_size.tensor_class({**mlp.manifest, "tensors": mlp_tensors}, "mean") == "internal"


def test_a_barrier_edit_to_both_reads_both(tmp_path: Path) -> None:
    fb = make_barrier_bundle(tmp_path)
    after = {}
    for name in ("barrier.1.layers.0.weight", "barrier.2.layers.2.weight"):
        v = fb.tensors[name].values64().astype(np.float32)
        v.reshape(-1)[0] += np.float32(0.25)
        after[name] = from_array(v)
    sized = edit_size.size(fb.tensors, after, fb.manifest)
    assert {t["name"]: t["class"] for t in sized["tensors"]} == {
        "barrier.1.layers.0.weight": "internal",
        "barrier.2.layers.2.weight": "output",
    }
    assert sized["class"] == "both"
