"""FP32 master weights for half-precision parameters (FR-028.11, N-01; FTID §7, IC-4).

The finding: a bf16 model trained at lr 1e-5 moved 15.6% of its entries in 200 steps and its
median first step was 0, because every update smaller than half a bf16 ulp rounds away. The
optimizer was built over the model's own bf16 parameters, and the guard that should have caught
it returned early for any optimizer whose class name ends in ``8bit`` on the false premise that
bitsandbytes keeps an FP32 master copy (it keeps none).

Everything here goes through the production entry points: :func:`training.optimizer.build`,
:func:`training.optimizer.warmup_scheduler` and :func:`training.step.run_one`, on the tiny
Llama of ``tests/support/enh018.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch

from core.errors import Refusal
from tests.support.enh018 import tiny
from training import optimizer as optimizer_module
from training.master_weights import MasterWeights
from training.run_config import RunConfig
from training.step import run_one

LR = 1e-5
CFG = RunConfig(learning_rate=LR, warmup_steps=0, batch_size=2, optimizer_state_precision="32bit")
IDS = torch.tensor([[5, 17, 33, 2, 9, 70, 11, 4], [8, 1, 99, 23, 7, 3, 64, 12]])


@dataclass
class _Batch:
    objective: str = "ce"


class _CrossEntropy:
    name = "ce"

    def loss(self, model: Any, batch: Any) -> Any:
        return model(input_ids=IDS, labels=IDS).loss.float()


class _Registry:
    def get(self, name: str) -> Any:
        assert name == "ce"
        return _CrossEntropy()


class _Source:
    def next(self) -> _Batch:
        return _Batch()


def _trainable(model: Any) -> dict[str, torch.Tensor]:
    return {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}


def _built(model: Any, cfg: RunConfig = CFG) -> tuple[MasterWeights, Any, Any]:
    masters = MasterWeights(model)
    optimizer, _identity = optimizer_module.build(model, cfg, masters=masters)
    scheduler = optimizer_module.warmup_scheduler(optimizer, cfg.warmup_steps)
    return masters, optimizer, scheduler


def _step(model: Any, masters: MasterWeights, optimizer: Any, scheduler: Any) -> Any:
    return run_one(
        model, optimizer, _Source(), objectives=_Registry(), masters=masters, scheduler=scheduler
    )


def test_reproduces_N01() -> None:
    """bf16, lr 1e-5, 200 steps on CPU with the 32-bit optimizer: >= 99% of the trained
    entries move (baseline 15.6%), and the median first-step move is >= 0.5 * lr.

    The trained weights are the FP32 masters - they are what the optimizer updates and what
    the bf16 parameters are rounded from after every step.
    """
    model = tiny(dtype=torch.bfloat16)
    masters, optimizer, scheduler = _built(model)
    named = dict(zip(masters.names(), masters.parameters(), strict=True))
    before = {n: t.detach().clone() for n, t in named.items()}

    _step(model, masters, optimizer, scheduler)
    first = torch.cat([(named[n].detach() - before[n]).abs().flatten() for n in named])
    assert float(first.median()) >= 0.5 * LR, (
        f"median first-step move {float(first.median()):.3e} < 0.5*lr: the update was lost to "
        f"rounding, i.e. the optimizer is not stepping FP32 masters"
    )

    for _ in range(199):
        _step(model, masters, optimizer, scheduler)
    moved = torch.cat([(named[n].detach() != before[n]).flatten() for n in named])
    share = float(moved.float().mean())
    assert share >= 0.99, f"only {share:.1%} of trained entries moved in 200 steps (N-01: 15.6%)"


def test_the_optimizer_is_built_over_fp32_masters_not_the_model() -> None:
    """Every tensor the optimizer holds is FP32 and none is a model parameter."""
    model = tiny(dtype=torch.bfloat16)
    masters, optimizer, _scheduler = _built(model)
    held = [p for group in optimizer.param_groups for p in group["params"]]
    model_ids = {id(p) for p in model.parameters()}
    assert len(held) == len(list(model.parameters()))
    assert all(p.dtype is torch.float32 for p in held)
    assert not any(id(p) in model_ids for p in held)
    assert {id(p) for p in held} == {id(p) for p in masters.parameters()}


def test_fp32_parameters_are_their_own_masters() -> None:
    """No copy for an FP32 model: the masters ARE the parameters (memory, and no drift)."""
    model = tiny()
    masters = MasterWeights(model)
    assert [id(p) for p in masters.parameters()] == [id(p) for p in model.parameters()]


def test_the_bf16_parameters_follow_their_masters_after_a_step() -> None:
    model = tiny(dtype=torch.bfloat16)
    masters, optimizer, scheduler = _built(model)
    for _ in range(3):
        _step(model, masters, optimizer, scheduler)
    for (name, p), m in zip(model.named_parameters(), masters.parameters(), strict=True):
        assert torch.equal(p.detach(), m.detach().to(p.dtype)), name
        assert p.grad is None, f"{name}: model gradient left allocated after the step"


def test_an_8bit_optimizer_over_half_precision_parameters_REFUSES() -> None:
    """M19. No class-name exemption: bitsandbytes 0.50 keeps no FP32 master copy."""

    class AdamW8bit:
        def __init__(self, params: list[Any]) -> None:
            self.param_groups = [{"params": params, "lr": LR}]

    half = [torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))]
    with pytest.raises(Refusal) as caught:
        optimizer_module.assert_fp32_master_weights(AdamW8bit(half), half)
    assert caught.value.code == "fp32_master_weights_absent"


def test_masters_round_trip_through_their_state_dict() -> None:
    model = tiny(dtype=torch.bfloat16)
    masters, optimizer, scheduler = _built(model)
    _step(model, masters, optimizer, scheduler)
    state = masters.state_dict()
    assert state and all(t.dtype is torch.float32 for t in state.values())

    other = MasterWeights(tiny(seed=1, dtype=torch.bfloat16))
    other.load_state_dict(state)
    for a, b in zip(masters.parameters(), other.parameters(), strict=True):
        assert torch.equal(a.detach(), b.detach())


def test_a_masters_state_that_does_not_fit_REFUSES() -> None:
    masters = MasterWeights(tiny(dtype=torch.bfloat16))
    state = masters.state_dict()
    name = next(iter(state))
    state[name] = torch.zeros(3)
    with pytest.raises(Refusal) as caught:
        masters.load_state_dict(state)
    assert caught.value.code == "trainer_state_inconsistent"
