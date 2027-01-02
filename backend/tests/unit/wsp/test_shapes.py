"""Feature 034 (FR-034.3; FTDD §6.2; FTASKS 1.3): ``wsp.shapes.check_mlp`` through
``bundles.check_kind``, one fixture per fault, each refused ``wsp_bundle_invalid`` naming the
tensor at fault; and the wiring: an import of a broken chain is refused naming the tensor (the
removal control deletes the ``shapes.check`` call in ``check_kind``).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core import runtime_settings
from core.errors import Refusal
from wsp import bundles
from wsp.fixture_bundle import make_mlp_bundle
from wsp.settings import WSPSettings

Manifest = dict[str, Any]


@pytest.fixture(autouse=True)
def _mlp_on() -> Iterator[None]:
    runtime_settings.apply({"wsp_mlp_enabled": True})
    yield
    runtime_settings.reset()


def _base(tmp_path: Path, **kwargs: Any) -> Manifest:
    return copy.deepcopy(make_mlp_bundle(tmp_path, **kwargs).manifest)


def _t(m: Manifest, name: str) -> dict[str, Any]:
    return next(t for t in m["tensors"] if t["name"] == name)


def _drop(m: Manifest, *names: str) -> None:
    m["tensors"] = [t for t in m["tensors"] if t["name"] not in names]


def _add(m: Manifest, name: str, shape: list[int], editable: bool = True) -> None:
    m["tensors"].append({"name": name, "shape": shape, "dtype": "float32", "editable": editable})


def _rename(m: Manifest, old: str, new: str) -> None:
    _t(m, old)["name"] = new


# The default fixture: d = 8, widths (6, 4): layers.0 [6, 8], layers.1 [4, 6], layers.2 [1, 4].
FAULTS: list[tuple[str, dict[str, Any], Callable[[Manifest], None], str | None]] = [
    (
        "non-contiguous-layers",
        {},
        lambda m: (
            _rename(m, "layers.1.weight", "layers.3.weight"),
            _rename(m, "layers.1.bias", "layers.3.bias"),
        ),
        "layers.1.weight",
    ),
    ("missing-bias", {}, lambda m: _drop(m, "layers.1.bias"), "layers.1.bias"),
    (
        "wrong-first-layer-width",
        {},
        lambda m: _t(m, "layers.0.weight").update(shape=[6, 7]),
        "layers.0.weight",
    ),
    (
        "broken-chain",
        {},
        lambda m: _t(m, "layers.1.weight").update(shape=[4, 5]),
        "layers.1.weight",
    ),
    (
        "last-layer-not-width-1",
        {},
        lambda m: (
            _t(m, "layers.2.weight").update(shape=[2, 4]),
            _t(m, "layers.2.bias").update(shape=[2]),
        ),
        "layers.2.weight",
    ),
    (
        "widths-mismatch",
        {},
        lambda m: m["function"]["mlp_probe"].update(widths=[6, 5]),
        None,
    ),
    ("wrong-mean-width", {}, lambda m: _t(m, "mean").update(shape=[7]), "mean"),
    ("wrong-std-width", {}, lambda m: _t(m, "std").update(shape=[9]), "std"),
    (
        "wrong-attention-query-width",
        {"rule": "attention"},
        lambda m: _t(m, "attention_query").update(shape=[7]),
        "attention_query",
    ),
    (
        "attention-query-without-the-rule",
        {},
        lambda m: _add(m, "attention_query", [8]),
        "attention_query",
    ),
    (
        "the-rule-without-attention-query",
        {"rule": "attention"},
        lambda m: _drop(m, "attention_query"),
        "attention_query",
    ),
    (
        "single-layer-mlp",
        {},
        lambda m: (
            _drop(m, "layers.1.weight", "layers.1.bias", "layers.2.weight", "layers.2.bias"),
            _t(m, "layers.0.weight").update(shape=[1, 8]),
            _t(m, "layers.0.bias").update(shape=[1]),
            m["function"]["mlp_probe"].update(widths=[]),
        ),
        "layers.0.weight",
    ),
    (
        "layernorm-missing-a-norm-weight",
        {"norm": "layernorm"},
        lambda m: _drop(m, "layers.1.norm.weight"),
        "layers.1.norm.weight",
    ),
    (
        "norm-tensor-of-the-wrong-width",
        {"norm": "layernorm"},
        lambda m: _t(m, "layers.0.norm.bias").update(shape=[5]),
        "layers.0.norm.bias",
    ),
    (
        "norm-tensors-under-norm-none",
        {},
        lambda m: (_add(m, "layers.0.norm.weight", [6]), _add(m, "layers.0.norm.bias", [6])),
        "layers.0.norm.weight",
    ),
    (
        "norm-tensor-on-the-output-layer",
        {"norm": "layernorm"},
        lambda m: _add(m, "layers.2.norm.weight", [1]),
        "layers.2.norm.weight",
    ),
    (
        "mean-without-std",
        {},
        lambda m: _drop(m, "std"),
        "std",
    ),
    (
        "weight-not-float32",
        {},
        lambda m: _t(m, "layers.1.weight").update(dtype="float64"),
        "layers.1.weight",
    ),
    (
        "mean-marked-editable",
        {},
        lambda m: _t(m, "mean").update(editable=True),
        "mean",
    ),
]


@pytest.mark.parametrize(
    ("kwargs", "fault", "tensor"),
    [f[1:] for f in FAULTS],
    ids=[f[0] for f in FAULTS],
)
def test_each_shape_fault_is_refused_naming_its_tensor(
    tmp_path: Path, kwargs: dict[str, Any], fault: Callable[[Manifest], None], tensor: str | None
) -> None:
    m = _base(tmp_path, **kwargs)
    bundles.check_kind(copy.deepcopy(m), WSPSettings())  # the unbroken fixture passes
    fault(m)
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert caught.value.code == "wsp_bundle_invalid"
    named = caught.value.details.get("tensor", caught.value.details.get("name"))
    assert named == tensor, caught.value.message


def test_a_single_layer_mlp_is_refused_naming_linear_probe(tmp_path: Path) -> None:
    m = _base(tmp_path)
    next(f for f in FAULTS if f[0] == "single-layer-mlp")[2](m)
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert "linear_probe" in caught.value.message


def test_a_float64_bias_is_admitted(tmp_path: Path) -> None:
    """P30's rule for ``bias`` applies to every ``*.bias``."""
    m = _base(tmp_path)
    _t(m, "layers.1.bias").update(dtype="float64")
    bundles.check_kind(m, WSPSettings())


@pytest.mark.parametrize("widths", [(3,), (6, 4), (5, 5, 5, 5)])
@pytest.mark.parametrize("norm", ["none", "layernorm"])
def test_every_well_formed_depth_passes(tmp_path: Path, widths: tuple[int, ...], norm: str) -> None:
    bundles.check_kind(_base(tmp_path, widths=widths, norm=norm), WSPSettings())


def test_an_import_of_a_broken_chain_is_refused_naming_the_tensor(tmp_path: Path) -> None:
    """The wiring (RW): the real import, whose heads file truly carries the broken chain (its
    bytes agree with the manifest), is refused at ``check_kind`` naming ``layers.1.weight``.
    Without the ``shapes.check`` call it fails elsewhere, under another message."""
    from tests.integration.wsp.mlp_env import MlpEnv, rewrite_heads
    from wsp.weight_ops.tensor import from_array

    env = MlpEnv(tmp_path)
    rewrite_heads(
        env.bundle,
        lambda t: {**t, "layers.1.weight": from_array(np.ones((4, 5), dtype=np.float32))},
    )
    try:
        outcome, row = env.run()
    finally:
        env.engine.dispose()
    assert outcome == "failed:wsp_bundle_invalid"
    failure = row["import_failure"]
    failure = json.loads(failure) if isinstance(failure, str) else failure
    assert "layers.1.weight" in failure["message"] and "chain" in failure["message"], failure
