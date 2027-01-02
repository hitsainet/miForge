"""Feature 034 (FR-034.4, FR-034.10; FTDD §6.4; FTASKS 2.2): the evaluator's MLP head.

Every activation x pooling rule x norm reproduces the parity scores of ``make_mlp_bundle``, whose
reference is pure Python (``math.erf``, ``math.fsum``; never the evaluator); the token logits also
equal a torch head built from the same tensors. miWorkbench 069's parity case file is not
published yet (FTASKS 2.1): when it is, its cases join these.

Controls (recorded in the 034-M report): M3 (exact ``gelu`` -> tanh form) and M3b (LayerNorm
variance over N-1) turn the gelu / layernorm parity cases red; RW: ``mlp_probe/v1`` deleted from
``evaluator.HEADS`` -> the import is refused ``wsp_phase_not_enabled`` and every parity case is red.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from core.errors import Refusal
from wsp.fixture_bundle import FixtureBundle, make_mlp_bundle, seal
from wsp.weight_ops import evaluator
from wsp.weight_ops.tensor import from_array
from wsp_worker import numerics

ACTIVATIONS = ("relu", "gelu", "gelu_tanh", "silu")


def _parity(fb: FixtureBundle) -> evaluator.ParityReport:
    return evaluator.parity(fb.manifest["function"], fb.tensors, fb.activations, fb.offsets)


@pytest.mark.parametrize("norm", ["none", "layernorm"])
@pytest.mark.parametrize("rule", evaluator.RULES)
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_every_activation_rule_and_norm_reproduces_the_reference(
    tmp_path: Path, activation: str, rule: str, norm: str
) -> None:
    fb = make_mlp_bundle(tmp_path, activation=activation, rule=rule, norm=norm, window=4)
    report = _parity(fb)
    assert report.ok, (report.worst_row, report.worst_abs_diff)
    # Far inside the tolerance, not at its edge: the reference and the evaluator agree to float32.
    assert report.worst_abs_diff < 1e-6


def _torch_head(fb: FixtureBundle) -> torch.nn.Module:
    block = fb.manifest["function"]["mlp_probe"]
    widths = list(block["widths"])
    act = {
        "relu": torch.nn.ReLU(),
        "gelu": torch.nn.GELU(approximate="none"),
        "gelu_tanh": torch.nn.GELU(approximate="tanh"),
        "silu": torch.nn.SiLU(),
    }[block["activation"]]
    modules: list[torch.nn.Module] = []
    previous = int(fb.manifest["practice"]["d_model"])
    for i, width in enumerate([*widths, 1]):
        linear = torch.nn.Linear(previous, width, dtype=torch.float64)
        linear.weight.data = torch.from_numpy(fb.tensors[f"layers.{i}.weight"].values64())
        linear.bias.data = torch.from_numpy(fb.tensors[f"layers.{i}.bias"].values64().reshape(-1))
        modules.append(linear)
        if i < len(widths):
            if block["norm"] == "layernorm":
                ln = torch.nn.LayerNorm(width, eps=block["norm_eps"], dtype=torch.float64)
                ln.weight.data = torch.from_numpy(fb.tensors[f"layers.{i}.norm.weight"].values64())
                ln.bias.data = torch.from_numpy(fb.tensors[f"layers.{i}.norm.bias"].values64())
                modules.append(ln)
            modules.append(act)
        previous = width
    return torch.nn.Sequential(*modules)


@pytest.mark.parametrize("norm", ["none", "layernorm"])
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_token_logits_equal_a_torch_head(tmp_path: Path, activation: str, norm: str) -> None:
    fb = make_mlp_bundle(tmp_path, activation=activation, norm=norm, widths=(7, 5, 3))
    head = evaluator.MlpHead.from_tensors(fb.tensors, fb.manifest["function"]["mlp_probe"])
    standard = head.standardise(fb.activations.astype(np.float64))
    with torch.no_grad():
        ref = _torch_head(fb)(torch.from_numpy(standard)).numpy().reshape(-1)
    assert np.max(np.abs(head.token_logits(standard) - ref)) < 1e-12


def test_a_one_ulp_change_in_a_hidden_bias_fails_parity_at_the_boundary(tmp_path: Path) -> None:
    """A case built at the boundary: hidden unit 0 of layer 1 reads only its bias (its incoming
    weights are zero) and is the only unit the output reads, with weight 1 and no output bias, so
    every score is that bias exactly. The tolerance is half of one float32 ulp of it: the bundle
    passes, and the same bias one ulp higher fails."""
    fb = make_mlp_bundle(tmp_path, activation="relu", widths=(6, 4))
    function = copy.deepcopy(fb.manifest["function"])
    w1 = fb.tensors["layers.1.weight"].values64().astype(np.float32)
    w1[0, :] = 0
    b1 = fb.tensors["layers.1.bias"].values64().astype(np.float32)
    b1[0] = np.float32(0.3)
    tensors = {
        **fb.tensors,
        "layers.1.weight": from_array(w1),
        "layers.1.bias": from_array(b1),
        "layers.2.weight": from_array(np.array([[1, 0, 0, 0]], dtype=np.float32)),
        "layers.2.bias": from_array(np.zeros(1, dtype=np.float32)),
    }
    rows = function["parity"]["rows"]
    base = evaluator.score_rows(function, tensors, fb.activations, fb.offsets, rows)
    assert np.all(base == np.float32(0.3))
    nudged = b1.copy()
    nudged[0] = np.nextafter(b1[0], np.float32(np.inf), dtype=np.float32)
    ulp = float(nudged[0]) - float(b1[0])
    edited = {**tensors, "layers.1.bias": from_array(nudged)}
    function["parity"].update(
        scores=[float(s) for s in base], tolerance=ulp / 2, relative_tolerance=0.0
    )
    assert evaluator.parity(function, tensors, fb.activations, fb.offsets).ok
    missed = evaluator.parity(function, edited, fb.activations, fb.offsets)
    assert not missed.ok and missed.worst_abs_diff == ulp
    with pytest.raises(Refusal) as caught:
        evaluator.require_parity(missed)
    assert caught.value.code == "wsp_bundle_parity_failed"


def test_the_paper_shape_layernorm_exact_gelu_case_passes(tmp_path: Path) -> None:
    """The shape of arXiv 2602.20102 Appendix C (``d -> ... -> 1`` with LayerNorm and exact GELU),
    scaled down: four hidden layers halving in width."""
    fb = make_mlp_bundle(
        tmp_path, activation="gelu", norm="layernorm", widths=(32, 16, 8, 4), d_model=64
    )
    report = _parity(fb)
    assert report.ok and report.worst_abs_diff < 1e-6, report


def test_the_heads_dispatch_names_the_mlp_kind() -> None:
    assert evaluator.HEADS["mlp_probe/v1"] is evaluator._mlp_rows
    assert numerics.ACTIVATIONS.keys() == set(ACTIVATIONS)


def _failure(row: dict[str, Any]) -> dict[str, Any]:
    value = row["import_failure"]
    return json.loads(value) if isinstance(value, str) else value


def test_the_import_runs_parity_and_refuses_a_miss(tmp_path: Path) -> None:
    from tests.integration.wsp.mlp_env import MlpEnv, mlp_enabled

    good = MlpEnv(tmp_path / "good", activation="gelu", norm="layernorm")
    bad = MlpEnv(tmp_path / "bad", activation="gelu", norm="layernorm")
    scores = bad.bundle.manifest["function"]["parity"]["scores"]
    scores[3] = scores[3] + 1e-3
    seal(bad.bundle.manifest)
    try:
        with mlp_enabled():
            assert good.run()[0] == "imported"
            outcome, row = bad.run()
        assert outcome == "failed:wsp_bundle_parity_failed"
        failure = _failure(row)
        assert failure["code"] == "wsp_bundle_parity_failed"
        row_id = bad.bundle.manifest["function"]["parity"]["rows"][3]
        assert f"practice row {row_id} " in failure["message"]
    finally:
        good.engine.dispose()
        bad.engine.dispose()
