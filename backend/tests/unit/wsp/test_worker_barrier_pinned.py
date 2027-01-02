"""Feature 034-B (FTID IC-4): the worker's barrier facts are the backend's, restated.

The worker imports nothing from ``wsp`` (FTDD §6.1's fence), so ``wsp_worker/barrier.py`` and the
barrier rows of ``wsp_worker/kinds.py`` hold literals. These tests pin each to the LIVE backend
object on the same inputs (never source text): the structural bar, ``fired``,
``disabled_barriers`` (the advice the engine gives after a write; the backend's copy refuses),
and which families are structural and scored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wsp.fixture_bundle import make_barrier_bundle
from wsp.models import KIND_SPECS
from wsp.weight_ops import barrier as backend
from wsp.weight_ops.evaluator import HEADS
from wsp.weight_ops.tensor import from_array
from wsp_worker import barrier as worker
from wsp_worker import kinds


def test_the_structural_bar_is_the_backends() -> None:
    assert worker.STRUCTURAL_THRESHOLD == backend.STRUCTURAL_THRESHOLD
    assert worker.STRUCTURAL == backend.STRUCTURAL
    edges = np.array(
        [0.0, -0.0, 1.401298464324817e-45, -1.401298464324817e-45, 1.0, -1.0, np.inf, np.nan],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(worker.fired(edges), backend.fired(edges))
    assert worker.fired(edges).tolist() == [False, False, True, False, True, False, True, False]


def test_the_structural_and_scorer_families_are_the_backends() -> None:
    structural = {
        kinds.FUNCTION_KINDS[s.function_kind]
        for s in KIND_SPECS.values()
        if s.verdict_family == "barrier"
    }
    assert kinds.STRUCTURAL_FAMILIES == structural
    # Every family the worker scores is a function kind the evaluator scores, and back.
    assert kinds.SCORER_FAMILIES == {kinds.FUNCTION_KINDS[k] for k in HEADS}


@pytest.fixture(scope="module")
def fx(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return make_barrier_bundle(Path(tmp_path_factory.mktemp("bar")), k=3, norm="layernorm")


def _zeroed(t: Any, entries: int | None = None) -> Any:
    values = t.values64().copy()
    if entries is None:
        values[...] = 0.0
    else:
        values.reshape(-1)[:entries] = 0.0
    return from_array(values.astype(np.float32))


PLANTS = {
    "none": {},
    "layer-0-weight-of-2": {"barrier.2.layers.0.weight": None},
    "norm-weight-of-0": {"barrier.0.layers.1.norm.weight": None},
    "output-weight-of-1": {"barrier.1.layers.2.weight": None},
    "two-barriers": {"barrier.0.layers.0.weight": None, "barrier.2.layers.1.weight": None},
    "a-bias-is-not-gating": {"barrier.1.layers.0.bias": None, "barrier.1.layers.1.norm.bias": None},
    "partly-zero": {"barrier.1.layers.0.weight": 5},
    "beyond-k": {"barrier.7.layers.0.weight": None},
}


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_disabled_barriers_is_the_backends(fx: Any, plant: str) -> None:
    tensors = dict(fx.tensors)
    for name, entries in PLANTS[plant].items():
        source = tensors.get(name) or fx.tensors["barrier.0.layers.0.weight"]
        tensors[name] = _zeroed(source, entries)
    expected = backend.disabled_barriers(fx.manifest, tensors)
    got = worker.disabled_barriers(
        fx.manifest["function"], {n: t.values64() for n, t in tensors.items()}
    )
    assert got == expected
    golden = {
        "none": [],
        "layer-0-weight-of-2": [2],
        "norm-weight-of-0": [0],
        "output-weight-of-1": [1],
        "two-barriers": [0, 2],
        "a-bias-is-not-gating": [],
        "partly-zero": [],
        "beyond-k": [],
    }
    assert got == golden[plant]


def test_disabled_barriers_is_empty_for_a_kind_without_sub_barriers(fx: Any) -> None:
    mlp = {"kind": "mlp_probe/v1", "mlp_probe": {"widths": [4]}}
    zero = {"barrier.0.layers.0.weight": np.zeros((4, 8))}
    assert worker.disabled_barriers(mlp, zero) == []
    assert worker.disabled_barriers(fx.manifest["function"], zero) == [0]
