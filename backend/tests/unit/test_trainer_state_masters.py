"""Masters and scheduler through trainer state, and the restore (FR-028.11, FR-028.12; 6.2, 6.3).

Real tensors, real ``trainer_state.write``/``read`` and the production
``tasks.restore_optimizer_state``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from core.errors import Refusal
from schemas.trainer_state import MASTER_WEIGHTS, TrainerStateDir
from training import optimizer as optimizer_module
from training import tasks, trainer_state
from training.master_weights import MasterWeights
from training.optimizer import OptimizerIdentity
from training.run_config import RunConfig

RUN = "run-masters"
CFG = RunConfig(
    learning_rate=1e-3, warmup_steps=10, batch_size=1, optimizer_state_precision="32bit"
)
ID = OptimizerIdentity(name="adamw-32bit", state="fresh")


class _Model(torch.nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(0.5, 1.5, 8).to(dtype))

    def gradient_checkpointing_enable(self) -> None:
        pass


def _trained(dtype: torch.dtype, steps: int) -> tuple[_Model, MasterWeights, Any, Any]:
    model = _Model(dtype)
    masters = MasterWeights(model)
    optimizer, _ = optimizer_module.build(model, CFG, masters=masters)
    scheduler = optimizer_module.warmup_scheduler(optimizer, CFG.warmup_steps)
    for _ in range(steps):
        (model.w.float() ** 2).sum().backward()
        masters.step(optimizer, scheduler)
    return model, masters, optimizer, scheduler


def _write(tmp: Path, step: int, **kw: Any) -> Path:
    return trainer_state.write(
        run_id=RUN, step=step, identity=ID, root=tmp, checkpoint_root=tmp / "ckpt", **kw
    )


def test_the_layout_admits_the_masters_file() -> None:
    assert TrainerStateDir(root=Path("/r"), step=1).file(MASTER_WEIGHTS).name == MASTER_WEIGHTS


def test_masters_and_scheduler_round_trip(tmp_path: Path) -> None:
    model, masters, optimizer, scheduler = _trained(torch.bfloat16, 5)
    path = _write(tmp_path, 5, optimizer=optimizer, scheduler=scheduler, masters=masters)
    assert (path / MASTER_WEIGHTS).is_file()

    model2, masters2, optimizer2, scheduler2 = _trained(torch.bfloat16, 0)
    with torch.no_grad():
        model2.w.copy_(model.w)
    tasks.restore_optimizer_state(
        optimizer2, ID, run_id=RUN, step=5, root=tmp_path, masters=masters2, scheduler=scheduler2
    )
    assert torch.equal(masters2.parameters()[0], masters.parameters()[0])
    assert scheduler2.get_last_lr() == pytest.approx(scheduler.get_last_lr())
    assert scheduler2.get_last_lr()[0] == pytest.approx(6 / 10 * CFG.learning_rate)


def test_absent_masters_are_rederived(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _m, _ms, optimizer, scheduler = _trained(torch.bfloat16, 3)
    _write(tmp_path, 3, optimizer=optimizer, scheduler=scheduler)  # no masters
    _m2, masters2, optimizer2, scheduler2 = _trained(torch.bfloat16, 0)
    before = masters2.parameters()[0].detach().clone()
    tasks.restore_optimizer_state(
        optimizer2, ID, run_id=RUN, step=3, root=tmp_path, masters=masters2, scheduler=scheduler2
    )
    assert torch.equal(masters2.parameters()[0], before)
    assert any(getattr(r, "master_state", None) == "rederived" for r in caplog.records)


def test_masters_that_do_not_fit_refuse(tmp_path: Path) -> None:
    _m, masters, optimizer, scheduler = _trained(torch.bfloat16, 2)
    _write(tmp_path, 2, optimizer=optimizer, scheduler=scheduler, masters=masters)
    _m2, masters32, optimizer32, scheduler32 = _trained(torch.float32, 0)  # no masters expected
    with pytest.raises(Refusal) as caught:
        tasks.restore_optimizer_state(
            optimizer32,
            ID,
            run_id=RUN,
            step=2,
            root=tmp_path,
            masters=masters32,
            scheduler=scheduler32,
        )
    assert caught.value.code == "trainer_state_inconsistent"


def test_a_pre_028_state_without_a_schedule_does_not_warm_up_again(tmp_path: Path) -> None:
    _m, _ms, optimizer, _s = _trained(torch.float32, 4)
    _write(tmp_path, 4, optimizer=optimizer)  # scheduler.pt holds {}
    _m2, masters2, optimizer2, scheduler2 = _trained(torch.float32, 0)
    tasks.restore_optimizer_state(
        optimizer2, ID, run_id=RUN, step=4, root=tmp_path, masters=masters2, scheduler=scheduler2
    )
    assert scheduler2.get_last_lr()[0] == pytest.approx(5 / 10 * CFG.learning_rate)
