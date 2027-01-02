"""Feature 034-B (FR-034.20; FTDD 6.2; FTASKS 11.2): the ``barrier_probe`` kind row and
``wsp.shapes.check_barrier`` through ``bundles.check_kind``.

One fixture per fault of FTDD 6.2's barrier rules, each refused ``wsp_bundle_invalid`` naming the
tensor at fault: sub-barriers contiguous from 0 to K-1, every sub-barrier an MLP with the block's
one ``widths``/``norm`` (so the same shape everywhere), one shared standardisation (a per-barrier
``barrier.0.mean`` has no role), kappa finite and > 0, delta finite, merge known. No K ceiling: a
K = 70 bundle imports, and a bundle over ``wsp_bundle_max_bytes`` is refused
``wsp_bundle_too_large`` whatever K is. RW: the ``CHECKS["barrier_probe/v1"]`` registration
removed turns the fault tests and the broken-chain import test red.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core import runtime_settings
from core.errors import Refusal
from wsp import bundles, shapes
from wsp.fixture_bundle import make_barrier_bundle
from wsp.models import KIND_SPECS, NONLINEAR_KINDS
from wsp.settings import WSPSettings

Manifest = dict[str, Any]


@pytest.fixture(autouse=True)
def _barrier_on() -> Iterator[None]:
    runtime_settings.apply({"wsp_barrier_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> Manifest:
    # K = 3, d = 8, widths (6, 4), layernorm: barrier.k.layers.0 [6, 8], .1 [4, 6], .2 [1, 4].
    return make_barrier_bundle(tmp_path_factory.mktemp("b")).manifest


def _t(m: Manifest, name: str) -> dict[str, Any]:
    return next(t for t in m["tensors"] if t["name"] == name)


def _drop(m: Manifest, *names: str) -> None:
    m["tensors"] = [t for t in m["tensors"] if t["name"] not in names]


def _drop_barrier(m: Manifest, k: int) -> None:
    m["tensors"] = [t for t in m["tensors"] if not t["name"].startswith(f"barrier.{k}.")]


def _rename_barrier(m: Manifest, old: int, new: int) -> None:
    for t in m["tensors"]:
        if t["name"].startswith(f"barrier.{old}."):
            t["name"] = f"barrier.{new}." + t["name"][len(f"barrier.{old}.") :]


def _block(m: Manifest) -> dict[str, Any]:
    block: dict[str, Any] = m["function"]["barrier"]
    return block


# ------------------------------------------------------------------------------ the kind row


def test_the_barrier_row_is_ftdd_6_2() -> None:
    spec = KIND_SPECS["barrier_probe"]
    assert spec.artifact_kind == "probe" and spec.function_kind == "barrier_probe/v1"
    assert spec.verdict_family == "barrier" and spec.setting == "wsp_barrier_enabled"
    assert tuple(spec.baselines) == ("barrier_refit", "diff_of_means", "threshold_recut")
    assert spec.templated() and "barrier_probe" in NONLINEAR_KINDS
    for read_only in ("mean", "std"):
        assert spec.has_role(read_only) and not spec.is_editable(read_only)
    # kappa, delta and the merge rule are function fields, never tensors.
    for name in ("kappa", "delta", "merge", "barrier.0.kappa"):
        assert not spec.has_role(name)


@pytest.mark.parametrize(
    "name",
    [
        "barrier.0.layers.0.weight",
        "barrier.0.layers.0.bias",
        "barrier.2.layers.1.norm.weight",
        "barrier.69.layers.4.norm.bias",
        "barrier.1000.layers.12345.weight",  # no digit cap on K or depth (D22)
    ],
)
def test_every_sub_barrier_layer_is_a_role_and_editable(name: str) -> None:
    spec = KIND_SPECS["barrier_probe"]
    assert spec.has_role(name) and spec.is_editable(name)


@pytest.mark.parametrize(
    "name",
    [
        "barrier.0.mean",
        "barrier.0.std",
        "barrier.01.layers.0.weight",
        "barrier.-1.layers.0.weight",
        "barrier.0.layers.0.weights",
        "barrier.0.layers.01.weight",
        "barrier.0.weight",
        "barrier..layers.0.weight",
        "barrier.0.layers.0.norm.gamma",
        "layers.0.weight",  # an MLP probe's name is no barrier role
        "weight",
        "attention_query",  # a barrier has no attention rule
        "xbarrier.0.layers.0.weight",
        "barrier.0.layers.0.weight\n",
    ],
)
def test_has_role_refuses_near_misses(name: str) -> None:
    spec = KIND_SPECS["barrier_probe"]
    assert not spec.has_role(name) and not spec.is_editable(name)


def _schema_name_pattern() -> re.Pattern[str]:
    root = Path(__file__).resolve().parents[4] / "docs" / "schemas"
    schema = json.loads((root / "miforge-wsp-bundle-v1.json").read_text(encoding="utf-8"))
    patterns = [
        branch["pattern"]
        for branch in schema["$defs"]["TensorEntry"]["properties"]["name"]["anyOf"]
        if "barrier" in branch.get("pattern", "")
    ]
    assert len(patterns) == 1, patterns
    return re.compile(patterns[0])


def test_the_barrier_templates_and_the_schema_pattern_name_the_same_tensors() -> None:
    """FR-034.20: the kind table is the only place a barrier role is spelled; the schema's name
    pattern agrees with the templates on every barrier candidate."""
    spec = KIND_SPECS["barrier_probe"]
    templates = frozenset(r for r in spec.roles if "{" in r)
    pattern = _schema_name_pattern()
    suffixes = ["weight", "bias", "norm.weight", "norm.bias", "weights", "norm.gamma", "norm", ""]
    indices = ["0", "1", "9", "10", "70", "01", "-1", "x", ""]
    agree = 0
    for k in indices:
        for i in indices:
            for s in suffixes:
                name = f"barrier.{k}.layers.{i}.{s}"
                by_template = spec.has_role(name, templates)
                assert by_template == (pattern.fullmatch(name) is not None), name
                agree += by_template
    assert agree == 5 * 5 * 4  # four suffixes over the five canonical indices, for k and i


# ------------------------------------------------------------------------------ the shape faults

FAULTS: list[tuple[str, Callable[[Manifest], None], str | None]] = [
    (
        "k-not-contiguous",
        lambda m: (_rename_barrier(m, 1, 3), _block(m).update(barriers=["0", "1", "2", "3"])),
        "barrier.1.layers.0.weight",
    ),
    ("k-beyond-the-names", lambda m: _rename_barrier(m, 1, 3), "barrier.3.layers.0.weight"),
    ("k-missing-last", lambda m: _drop_barrier(m, 2), "barrier.2.layers.0.weight"),
    (
        "k-more-than-named",
        lambda m: _block(m).update(barriers=["0", "1"]),
        "barrier.2.layers.0.weight",
    ),
    ("no-barrier-named", lambda m: _block(m).update(barriers=[]), None),
    (
        "a-sub-barrier-with-other-widths",
        lambda m: (
            _t(m, "barrier.1.layers.0.weight").update(shape=[5, 8]),
            _t(m, "barrier.1.layers.0.bias").update(shape=[5]),
            _t(m, "barrier.1.layers.0.norm.weight").update(shape=[5]),
            _t(m, "barrier.1.layers.0.norm.bias").update(shape=[5]),
            _t(m, "barrier.1.layers.1.weight").update(shape=[4, 5]),
        ),
        None,
    ),
    (
        "a-sub-barrier-one-layer-deeper",
        lambda m: m["tensors"].extend(
            [
                {"name": "barrier.2.layers.3.weight", "shape": [1, 1], "dtype": "float32"},
                {"name": "barrier.2.layers.3.bias", "shape": [1], "dtype": "float32"},
            ]
        ),
        None,
    ),
    (
        "a-sub-barrier-without-its-norm",
        lambda m: _drop(m, "barrier.2.layers.1.norm.weight"),
        "barrier.2.layers.1.norm.weight",
    ),
    (
        "a-norm-tensor-on-a-sub-barriers-output-layer",
        lambda m: m["tensors"].append(
            {"name": "barrier.0.layers.2.norm.weight", "shape": [1], "dtype": "float32"}
        ),
        "barrier.0.layers.2.norm.weight",
    ),
    (
        "a-broken-chain-in-one-sub-barrier",
        lambda m: _t(m, "barrier.2.layers.1.weight").update(shape=[4, 5]),
        "barrier.2.layers.1.weight",
    ),
    (
        "a-sub-barrier-output-not-width-1",
        lambda m: (
            _t(m, "barrier.0.layers.2.weight").update(shape=[2, 4]),
            _t(m, "barrier.0.layers.2.bias").update(shape=[2]),
        ),
        "barrier.0.layers.2.weight",
    ),
    (
        "a-per-barrier-mean",
        lambda m: m["tensors"].append(
            {"name": "barrier.0.mean", "shape": [8], "dtype": "float32", "editable": False}
        ),
        "barrier.0.mean",
    ),
    ("mean-without-std", lambda m: _drop(m, "std"), "std"),
    ("wrong-mean-width", lambda m: _t(m, "mean").update(shape=[7]), "mean"),
    ("kappa-zero", lambda m: _block(m).update(kappa=0.0), None),
    ("kappa-negative", lambda m: _block(m).update(kappa=-2.0), None),
    ("kappa-infinite", lambda m: _block(m).update(kappa=float("inf")), None),
    ("kappa-nan", lambda m: _block(m).update(kappa=float("nan")), None),
    ("kappa-missing", lambda m: _block(m).pop("kappa"), None),
    ("delta-infinite", lambda m: _block(m).update(delta=float("-inf")), None),
    ("delta-not-a-number", lambda m: _block(m).update(delta="0"), None),
    ("merge-unknown", lambda m: _block(m).update(merge="mean"), None),
    # D50b (operator, 2026-12-28; review 034-B): lse is the only merge.
    ("merge-min", lambda m: _block(m).update(merge="min"), None),
    ("score-other", lambda m: _block(m).update(score="max"), None),
    (
        "a-weight-not-float32",
        lambda m: _t(m, "barrier.1.layers.0.weight").update(dtype="float64"),
        "barrier.1.layers.0.weight",
    ),
    (
        "mean-marked-editable",
        lambda m: _t(m, "mean").update(editable=True),
        "mean",
    ),
    (
        "a-sub-barrier-layer-marked-read-only",
        lambda m: _t(m, "barrier.1.layers.1.bias").update(editable=False),
        "barrier.1.layers.1.bias",
    ),
]


@pytest.mark.parametrize(("fault", "tensor"), [f[1:] for f in FAULTS], ids=[f[0] for f in FAULTS])
def test_each_barrier_fault_is_refused_naming_its_tensor(
    fixture: Manifest, fault: Callable[[Manifest], None], tensor: str | None
) -> None:
    m = copy.deepcopy(fixture)
    bundles.check_kind(copy.deepcopy(m), WSPSettings())  # the unbroken fixture passes
    fault(m)
    for t in m["tensors"]:
        t.setdefault("editable", KIND_SPECS["barrier_probe"].is_editable(t["name"]))
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert caught.value.code == "wsp_bundle_invalid"
    named = caught.value.details.get("tensor", caught.value.details.get("name"))
    assert named == tensor, caught.value.message


def test_a_missing_middle_sub_barrier_is_named_as_missing(fixture: Manifest) -> None:
    """Review 034-B (mutation SH1 survived): the contiguity rule names the missing sub-barrier.
    Without it the per-barrier MLP check still refuses the bundle, on the same tensor name, but
    says the sub-barrier needs a hidden layer, which is not what is wrong."""
    m = copy.deepcopy(fixture)
    _drop_barrier(m, 1)
    for t in m["tensors"]:
        t.setdefault("editable", KIND_SPECS["barrier_probe"].is_editable(t["name"]))
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert caught.value.code == "wsp_bundle_invalid"
    assert "Sub-barrier indices are contiguous from 0: barrier.1 is missing." in (
        caught.value.message
    )


def test_each_scalar_fault_names_its_field(fixture: Manifest) -> None:
    """The faults that name no tensor say which function field is wrong."""
    for field, value, word in (
        ("kappa", 0.0, "kappa"),
        ("delta", float("nan"), "delta"),
        ("merge", "mean", "merge"),
        ("merge", "min", "merge"),
        ("score", "max", "score"),
    ):
        m = copy.deepcopy(fixture)
        _block(m)[field] = value
        with pytest.raises(Refusal) as caught:
            bundles.check_kind(m, WSPSettings())
        assert f"function.barrier.{word}" in caught.value.message, caught.value.message


@pytest.mark.parametrize("k", [1, 2, 5])
@pytest.mark.parametrize("norm", ["none", "layernorm"])
def test_every_well_formed_barrier_passes(tmp_path: Path, k: int, norm: str) -> None:
    fb = make_barrier_bundle(tmp_path, k=k, norm=norm, widths=(3,))
    bundles.check_kind(copy.deepcopy(fb.manifest), WSPSettings())


def test_the_shape_check_is_registered_for_the_barrier_function_kind(fixture: Manifest) -> None:
    """The live registry: ``shapes.check`` dispatches a barrier manifest to ``check_barrier``
    (a fault planted in the manifest is found through ``shapes.check``, not only directly)."""
    m = copy.deepcopy(fixture)
    assert shapes.check(m) is None
    _drop_barrier(m, 2)
    fault = shapes.check(m)
    assert fault is not None and fault.tensor == "barrier.2.layers.0.weight"


# ------------------------------------------------------------------- the real import (bytes)


def _import(env: Any) -> tuple[str, dict[str, Any]]:
    try:
        return env.run()
    finally:
        env.engine.dispose()


def _failure(row: dict[str, Any]) -> dict[str, Any]:
    value = row["import_failure"]
    return json.loads(value) if isinstance(value, str) else value


def test_a_k_70_barrier_within_the_byte_limit_imports(tmp_path: Path) -> None:
    """D22: no K ceiling. Seventy sub-barriers through the real import (check_kind, the files,
    parity on the composed score)."""
    from tests.integration.wsp.barrier_env import BarrierEnv

    env = BarrierEnv(tmp_path, k=70, widths=(3,))
    outcome, row = _import(env)
    assert outcome == "imported", _failure(row)
    assert row["bundle_kind"] == "barrier_probe"
    manifest = row["manifest"]
    manifest = json.loads(manifest) if isinstance(manifest, str) else manifest
    assert len(manifest["function"]["barrier"]["barriers"]) == 70


@pytest.mark.parametrize("k", [1, 70])
def test_a_bundle_over_the_byte_limit_is_refused_whatever_k(tmp_path: Path, k: int) -> None:
    from tests.integration.wsp.barrier_env import BarrierEnv

    env = BarrierEnv(tmp_path, k=k, widths=(3,))
    total = sum(int(f["bytes"]) for f in env.manifest["files"])
    env.settings = env.settings.model_copy(update={"wsp_bundle_max_bytes": total - 1})
    outcome, row = _import(env)
    assert outcome == "failed:wsp_bundle_too_large", _failure(row)
    assert str(total) in _failure(row)["message"]


def test_an_import_of_a_broken_barrier_chain_is_refused_naming_the_tensor(tmp_path: Path) -> None:
    """The wiring (RW): the real import, whose heads file truly carries the broken chain in
    sub-barrier 2 (its bytes agree with the manifest), is refused at ``check_kind`` naming
    ``barrier.2.layers.1.weight``. With the ``CHECKS["barrier_probe/v1"]`` registration removed
    it fails later, under another message."""
    from tests.integration.wsp.barrier_env import BarrierEnv
    from tests.integration.wsp.mlp_env import rewrite_heads
    from wsp.weight_ops.tensor import from_array

    env = BarrierEnv(tmp_path)
    rewrite_heads(
        env.bundle,
        lambda t: {**t, "barrier.2.layers.1.weight": from_array(np.ones((4, 5), np.float32))},
    )
    outcome, row = _import(env)
    assert outcome == "failed:wsp_bundle_invalid"
    message = _failure(row)["message"]
    assert "barrier.2.layers.1.weight" in message and "chain" in message, message
