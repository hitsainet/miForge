"""The practice measure on a card for MLP heads (034 FTASKS 4.5, D29; FTDD §6.4a) and the card a
measure picks (4.7, D33).

CI has no CUDA, so :class:`DevicePractice` runs on torch's CPU device: the same code a card runs.
It is held to two references it does not share code with: the numpy evaluator
(``evaluator.score_rows``, the :data:`HEADS` dispatch) and the fixture bundle's pure-Python parity
scores (``make_mlp_bundle``), on every activation x rule x norm, within the bundle's own parity
tolerance (never a bare ``rel 1e-9``: goldens need cross-CPU tolerance).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from core.errors import Refusal
from wsp import practice_device
from wsp.fixture_bundle import make_mlp_bundle
from wsp.practice_device import (
    CPU,
    DEVICE_KINDS,
    FALLBACK_CODES,
    DevicePractice,
    MeasureDevice,
    row_scores,
)
from wsp.weight_ops.evaluator import HEADS, score_rows
from wsp.weight_ops.tensor import Tensor, from_array

RULES = ("mean", "max", "last", "softmax", "attention", "rolling_mean_max")
ACTIVATIONS = ("relu", "gelu", "gelu_tanh", "silu")
NORMS = ("none", "layernorm")
CPU_TORCH = MeasureDevice("cpu-torch")  # kind != "cuda": no card memory check


def _within(got: np.ndarray, want: np.ndarray, parity: dict[str, Any]) -> None:
    bound = float(parity["tolerance"]) + float(parity.get("relative_tolerance", 0.0)) * np.abs(want)
    diff = np.abs(np.asarray(got, dtype=np.float64) - np.asarray(want, dtype=np.float64))
    assert np.all(diff <= bound), (diff.max(), bound.min())


def _bundle(tmp_path: Path, rule: str, activation: str, norm: str, seed: int = 0) -> Any:
    tau = 0.7 if rule == "softmax" else None
    window = 3 if rule == "rolling_mean_max" else None
    return make_mlp_bundle(
        tmp_path / f"{rule}-{activation}-{norm}-{seed}",
        rule=rule,
        activation=activation,
        norm=norm,
        tau=tau,
        window=window,
        seed=seed,
    )


def test_the_device_table_scores_exactly_the_kinds_the_evaluator_scores() -> None:
    """IC-1: one kind table per scorer, the same keys (barrier joins both in 034-B)."""
    assert set(DEVICE_KINDS) == set(HEADS)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("rule", RULES)
def test_the_card_answers_the_mlp_function_within_parity_tolerance(
    tmp_path: Path, rule: str, activation: str, norm: str
) -> None:
    fb = _bundle(tmp_path, rule, activation, norm)
    function = fb.manifest["function"]
    parity = function["parity"]
    rows = np.arange(fb.offsets.size - 1)
    on = DevicePractice(
        function, fb.activations, fb.offsets, CPU_TORCH, torch_device=torch.device("cpu")
    )
    # Two heads in one pass: the fixture's own and one with every hidden weight halved.
    other = dict(fb.tensors)
    other["layers.0.weight"] = from_array(
        (fb.tensors["layers.0.weight"].values64() * 0.5).astype(np.float32)
    )
    got = on.scores([fb.tensors, other])
    assert got.shape == (2, rows.size) and on.passes == 1
    # The independent pure-Python reference on the parity rows ...
    _within(got[0][parity["rows"]], np.asarray(parity["scores"]), parity)
    # ... and the CPU evaluator on every row, for both heads.
    for i, head in enumerate((fb.tensors, other)):
        want = score_rows(function, head, fb.activations, fb.offsets, rows).astype(np.float64)
        _within(got[i], want, parity)


def _hostile_layernorm_head(d: int = 8, width: int = 4) -> tuple[dict[str, Tensor], Any, Any]:
    """A LayerNorm head whose standardisation must be APPLIED: a mean of 1e7 beside a spread of
    about 1, and first-layer rows that differ by 1e-5, so the pre-activations' spread is tiny and
    the LayerNorm after them divides by it. Folding ``(z - mean) / std`` into the first layer
    cancels two numbers near 1e7 and leaves a rounding error the LayerNorm amplifies."""
    rng = np.random.default_rng(7)
    mean = np.full(d, 1.0e7)
    std = np.abs(rng.standard_normal(d)) + 0.5
    base = rng.standard_normal(d)
    w0 = base[None, :] + 1e-5 * rng.standard_normal((width, d))
    tensors = {
        "mean": from_array(mean.astype(np.float64)),
        "std": from_array(std.astype(np.float64)),
        "layers.0.weight": from_array(w0.astype(np.float64)),
        "layers.0.bias": from_array(np.zeros(width)),
        "layers.0.norm.weight": from_array(np.ones(width)),
        "layers.0.norm.bias": from_array(np.zeros(width)),
        "layers.1.weight": from_array(rng.standard_normal((1, width))),
        "layers.1.bias": from_array(np.zeros(1)),
    }
    lengths = rng.integers(1, 6, size=30)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    acts = (1.0e7 + rng.standard_normal((int(offsets[-1]), d)) * std).astype(np.float32)
    return tensors, acts, offsets


def test_standardisation_is_applied_not_folded_through_a_layernorm_head() -> None:
    """NC (FTASKS 4.5): fold standardisation into the first layer of a LayerNorm head and this
    goes red."""
    tensors, acts, offsets = _hostile_layernorm_head()
    function = {
        "kind": "mlp_probe/v1",
        "mlp_probe": {
            "rule": "mean",
            "params": {},
            "activation": "gelu",
            "widths": [4],
            "norm": "layernorm",
            "norm_eps": 1e-12,
        },
    }
    parity = {"tolerance": 1e-4, "relative_tolerance": 1e-4}
    rows = np.arange(offsets.size - 1)
    want = score_rows(function, tensors, acts, offsets, rows).astype(np.float64)
    assert np.std(want) > 1e-3  # the head answers something, not a constant
    got = DevicePractice(
        function, acts, offsets, CPU_TORCH, torch_device=torch.device("cpu")
    ).scores([tensors])[0]
    _within(got, want, parity)


def test_an_mlp_head_too_wide_for_the_card_refuses_a_fallback_code_and_scores_on_cpu(
    tmp_path: Path,
) -> None:
    """The card's hidden term sizes the chunks; a head no chunk can hold refuses
    ``wsp_measure_device_memory_insufficient`` (a fallback code), and ``row_scores`` answers on the
    CPU and says so."""
    fb = _bundle(tmp_path, "mean", "relu", "none")
    card = MeasureDevice("cuda", "GPU-00000000-0000-0000-0000-000000000000", "Test card", 0)
    on = DevicePractice(
        fb.manifest["function"],
        fb.activations,
        fb.offsets,
        card,
        torch_device=torch.device("cpu"),
        budget_bytes=1 << 30,
    )
    narrow = on.per_token_bytes(1)
    on.scores([fb.tensors])
    # One head's peak: the standardised copy (d = 8) beside the first layer's product (6).
    assert on.hidden_words == 8 + 6
    assert on.per_token_bytes(1) > narrow
    widest = int(np.diff(fb.offsets).max())
    fits_linear_only = widest * (narrow) + 4096
    on.budget_bytes = fits_linear_only
    with pytest.raises(Refusal) as refused:
        on.scores([fb.tensors])
    assert refused.value.code == "wsp_measure_device_memory_insufficient"
    assert refused.value.code in FALLBACK_CODES

    class Tiny(DevicePractice):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["torch_device"] = torch.device("cpu")
            kwargs["budget_bytes"] = fits_linear_only
            super().__init__(*args, **kwargs)

    rows = list(range(fb.offsets.size - 1))
    import wsp.practice_device as pd

    real = pd.DevicePractice
    pd.DevicePractice = Tiny  # type: ignore[misc]
    try:
        scored, used = row_scores(
            fb.manifest["function"], fb.tensors, fb.activations, fb.offsets, rows, card
        )
    finally:
        pd.DevicePractice = real  # type: ignore[misc]
    assert used is CPU and used.record()["kind"] == "cpu"
    _within(
        scored,
        score_rows(fb.manifest["function"], fb.tensors, fb.activations, fb.offsets, rows),
        fb.manifest["function"]["parity"],
    )


def test_a_kind_outside_the_table_still_refuses_by_name() -> None:
    acts = np.zeros((3, 4), dtype=np.float32)
    with pytest.raises(Refusal) as refused:
        DevicePractice({"kind": "sae/v1"}, acts, np.array([0, 3]), CPU_TORCH)
    assert refused.value.code == "wsp_phase_not_enabled"


# ------------------------------------------------------------- 4.7: the card a measure picks

UUIDS = (
    "GPU-aaaaaaaa-0000-0000-0000-000000000000",
    "GPU-bbbbbbbb-0000-0000-0000-000000000000",
    "GPU-cccccccc-0000-0000-0000-000000000000",
)


def _inventory(monkeypatch: pytest.MonkeyPatch, free: dict[str, int]) -> None:
    from core import gpu

    listed = [gpu.Device(u, f"Card {u[4]}", i) for i, u in enumerate(UUIDS)]
    monkeypatch.setattr(practice_device, "cuda_available", lambda: True)
    monkeypatch.setattr(gpu, "list_devices", lambda: listed)
    monkeypatch.setattr(gpu, "free_memory_by_uuid", lambda: dict(free))
    monkeypatch.setattr(
        gpu, "resolve_device", lambda request: next(d for d in listed if d.uuid == request)
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    # torch numbers the cards in another order than the driver.
    monkeypatch.setattr(practice_device, "_torch_uuid", lambda i: (UUIDS[2], UUIDS[0], UUIDS[1])[i])


@pytest.mark.parametrize("request_", ["first", ""])
def test_first_or_unset_takes_the_card_with_the_most_free_memory_by_uuid(
    monkeypatch: pytest.MonkeyPatch, request_: str
) -> None:
    """D33: the most-free card (the second listed here), never the first in bus order."""
    _inventory(monkeypatch, {UUIDS[0]: 2 << 30, UUIDS[1]: 20 << 30, UUIDS[2]: 9 << 30})
    got = practice_device.select(request_)
    assert (got.kind, got.gpu_uuid, got.torch_index) == ("cuda", UUIDS[1], 2)
    assert got.record() == {"kind": "cuda", "gpu_uuid": UUIDS[1], "name": "Card b"}


def test_a_uuid_pins_its_card_whatever_is_free(monkeypatch: pytest.MonkeyPatch) -> None:
    _inventory(monkeypatch, {UUIDS[0]: 2 << 30, UUIDS[1]: 20 << 30, UUIDS[2]: 9 << 30})
    got = practice_device.select(UUIDS[0])
    assert (got.gpu_uuid, got.torch_index) == (UUIDS[0], 1)
