"""Operator D40 (2026-12-27): an ``mlp_probe`` run's minimum time budget scales by the kind's
measured cost ratio to a linear head (``capacity.KIND_COST_RATIO``). The same budget and practice
set that a linear run passes is refused for an MLP run, and the fix names the scaled seconds.

034-B (FTASKS 11.6): a ``barrier_probe`` run's ratio is one sub-barrier's measured cost times the K
its manifest names (``capacity.KIND_COST_UNITS``).

Control: ``cost_ratio`` returning 1.0 -> red; the barrier's K ignored -> red.

034-B debt (D48): an MLP or barrier head's ratio is scaled to its own widths and d_model
(``capacity.size_scale``), pinned to the bench's measurements; the other kinds are unchanged.
Controls: the scaling dropped -> red; the barrier's size row removed -> red."""

from __future__ import annotations

from typing import Any

import pytest

from wsp import capacity
from wsp.settings import WSPSettings


def _manifest(kind: str) -> dict[str, Any]:
    return {"bundle_kind": kind, "practice": {"tokens": 1000, "d_model": 100, "dtype": "float32"}}


def test_an_mlp_run_needs_its_cost_ratio_more_time() -> None:
    settings = WSPSettings(wsp_forward_pass_bytes_per_s=400_000)  # 1 s per linear pass
    ratio = capacity.KIND_COST_RATIO["mlp_probe"]
    assert ratio > 10
    assert capacity.forward_pass_s(_manifest("linear_probe"), settings) == 1.0
    assert capacity.forward_pass_s(_manifest("mlp_probe"), settings) == ratio
    budgets = {"forward_passes": 10, "time_s": 10}
    assert capacity.time_refusal(budgets, _manifest("linear_probe"), settings) is None
    found = capacity.time_refusal(budgets, _manifest("mlp_probe"), settings)
    assert found is not None and found[0] == capacity.TIME_CODE
    assert f"at least {int(10 * ratio) + 1}" in found[2]
    assert "cost ratio" in found[1]


def test_a_barrier_run_needs_k_sub_barriers_worth_of_time() -> None:
    settings = WSPSettings(wsp_forward_pass_bytes_per_s=400_000)  # 1 s per linear pass
    per_barrier = capacity.KIND_COST_RATIO["barrier_probe"]
    assert 10 < per_barrier < capacity.KIND_COST_RATIO["mlp_probe"]
    for k in (1, 4):
        manifest = {
            **_manifest("barrier_probe"),
            "function": {"kind": "barrier_probe/v1", "barrier": {"barriers": list("abcd"[:k])}},
        }
        assert capacity.forward_pass_s(manifest, settings) == per_barrier * k
    budgets = {"forward_passes": 10, "time_s": 10 * per_barrier}  # one sub-barrier's worth
    assert capacity.time_refusal(budgets, manifest, settings) is not None
    assert capacity.time_refusal(budgets, {**manifest, "function": {}}, settings) is None


# ------------------------------------------------------- 034-B debt (D48): scaled to the head


def _sized(kind: str, widths: list[int] | None, d_model: int, k: int = 0) -> dict[str, Any]:
    block: dict[str, Any] = {} if widths is None else {"widths": widths}
    key = {"mlp_probe": "mlp_probe", "barrier_probe": "barrier"}.get(kind, kind)
    if k:
        block["barriers"] = [str(n) for n in range(k)]
    return {
        "bundle_kind": kind,
        "function": {"kind": f"{kind}/v1", key: block},
        "practice": {"tokens": 1000, "d_model": d_model, "dtype": "float32"},
    }


#: Work per token per input channel, counted by hand: every layer's multiply-adds plus 1,500 per
#: hidden unit (``HIDDEN_UNIT_MACS``). The bench head: d 2048, one hidden layer of 256.
BENCH = (2048 * 256 + 256 * 1 + 1500 * 256) / 2048
#: The share of each kind's bench cost that does not grow with its head (fitted, written here).
FIXED = {"mlp_probe": 0.38, "barrier_probe": 0.19}


def _want(kind: str, per_channel: float) -> float:
    measured = capacity.KIND_COST_RATIO[kind]
    return measured * (FIXED[kind] + (1 - FIXED[kind]) * per_channel / BENCH)


def test_the_bench_shape_costs_the_measured_ratio_and_a_wider_d_model_less() -> None:
    mlp = capacity.KIND_COST_RATIO["mlp_probe"]
    assert capacity.cost_ratio(_sized("mlp_probe", [256], 2048)) == mlp
    # The same widths over twice the channels: the read doubles with d (the linear head's cost),
    # the hidden layer's activations do not.
    at_4096 = (4096 * 256 + 256 + 1500 * 256) / 4096
    got = capacity.cost_ratio(_sized("mlp_probe", [256], 4096))
    assert got == pytest.approx(_want("mlp_probe", at_4096), rel=1e-12)
    assert got < mlp


@pytest.mark.parametrize(
    ("widths", "per_channel"),
    [
        ([512], (2048 * 512 + 512 + 1500 * 512) / 2048),
        ([256, 256], (2048 * 256 + 256 * 256 + 256 + 1500 * 512) / 2048),
        ([1024, 64], (2048 * 1024 + 1024 * 64 + 64 + 1500 * 1088) / 2048),
        ([32], (2048 * 32 + 32 + 1500 * 32) / 2048),
    ],
)
def test_an_mlp_heads_ratio_scales_with_its_work(widths: list[int], per_channel: float) -> None:
    got = capacity.cost_ratio(_sized("mlp_probe", widths, 2048))
    assert got == pytest.approx(_want("mlp_probe", per_channel), rel=1e-12)
    assert got > 1  # never cheaper than the linear read it includes


def test_a_barrier_heads_ratio_scales_per_sub_barrier_times_k() -> None:
    per_barrier = capacity.KIND_COST_RATIO["barrier_probe"]
    assert capacity.cost_ratio(_sized("barrier_probe", [256], 2048, k=3)) == per_barrier * 3
    per_channel = (2048 * 512 + 512 + 1500 * 512) / 2048
    got = capacity.cost_ratio(_sized("barrier_probe", [512], 2048, k=5))
    assert got == pytest.approx(_want("barrier_probe", per_channel) * 5, rel=1e-12)


#: The bench's figures of 2026-12-28 (warm score over the linear head's, CPU only; the module's
#: KIND_SIZE_BLOCKS comment): (kind, d_model, widths, measured), the first of each kind the base.
MEASURED = [
    ("mlp_probe", 2048, [256], (17.57 + 16.66) / 2),
    ("mlp_probe", 2048, [512], 28.39),
    ("mlp_probe", 2048, [256, 256], 22.99),
    ("mlp_probe", 2048, [1024], 53.51),
    ("mlp_probe", 4096, [256], 14.86),
    ("barrier_probe", 2048, [256], 13.84),
    ("barrier_probe", 2048, [512], 25.12),
    ("barrier_probe", 2048, [1024], 48.4),
    ("barrier_probe", 2048, [256, 256], 19.02),
]


@pytest.mark.parametrize(("kind", "d_model", "widths", "measured"), MEASURED)
def test_the_scaling_predicts_the_bench_within_ten_percent(
    kind: str, d_model: int, widths: list[int], measured: float
) -> None:
    base = next(m for k, d, w, m in MEASURED if k == kind)
    k = 3 if kind == "barrier_probe" else 0
    predicted = capacity.cost_ratio(_sized(kind, widths, d_model, k)) / capacity.cost_ratio(
        _sized(kind, [256], 2048, k)
    )
    assert predicted == pytest.approx(measured / base, rel=0.10)


@pytest.mark.parametrize("kind", ["linear_probe", "sae", "jlens_layers", "jlens_watchlist"])
def test_the_other_kinds_are_unchanged(kind: str) -> None:
    for d_model in (64, 2048, 8192):
        assert capacity.cost_ratio(_sized(kind, [4096], d_model)) == 1.0


def test_a_wide_mlp_needs_more_time_than_the_bench_shape() -> None:
    """The same budget passes a bench-shaped MLP run and is refused for one four times as wide
    (before, both read the bench's ratio)."""
    settings = WSPSettings(wsp_forward_pass_bytes_per_s=400_000)
    bench = _sized("mlp_probe", [256], 2048)
    wide = _sized("mlp_probe", [1024], 2048)
    per_pass = 1000 * 2048 * 4 / 400_000 * capacity.KIND_COST_RATIO["mlp_probe"]
    budgets = {"forward_passes": 10, "time_s": 10 * per_pass}
    assert capacity.time_refusal(budgets, bench, settings) is None
    found = capacity.time_refusal(budgets, wide, settings)
    assert found is not None and found[0] == capacity.TIME_CODE
    assert "scaled to its widths" in found[1]
