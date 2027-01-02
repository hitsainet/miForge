"""Linear warmup applied and recorded (FR-028.12, N-02; FTID §7).

The finding: ``warmup_steps`` was validated, hashed and recorded, and no scheduler existed, so
step 1 moved the weights by the full learning rate and every step record wrote the configured
rate. Here step 1 uses lr/W, the record writes the rate the update used, and a resume
continues the schedule where it stopped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.support.enh018 import tiny
from training import optimizer as optimizer_module
from training.master_weights import MasterWeights
from training.run_config import RunConfig
from training.step import run_one
from training.step_record import StepWriter

LR = 1e-3
W = 100
CFG = RunConfig(learning_rate=LR, warmup_steps=W, batch_size=2, optimizer_state_precision="32bit")
IDS = torch.tensor([[5, 17, 33, 2, 9, 70, 11, 4], [8, 1, 99, 23, 7, 3, 64, 12]])


class _Batch:
    objective = "ce"


class _CrossEntropy:
    name = "ce"

    def loss(self, model: Any, batch: Any) -> Any:
        return model(input_ids=IDS, labels=IDS).loss


class _Registry:
    def get(self, name: str) -> Any:
        return _CrossEntropy()


class _Source:
    def next(self) -> _Batch:
        return _Batch()


def _built(model: Any) -> tuple[MasterWeights, Any, Any]:
    masters = MasterWeights(model)
    optimizer, _ = optimizer_module.build(model, CFG, masters=masters)
    return masters, optimizer, optimizer_module.warmup_scheduler(optimizer, CFG.warmup_steps)


def _step(model: Any, built: tuple[MasterWeights, Any, Any]) -> Any:
    masters, optimizer, scheduler = built
    return run_one(
        model, optimizer, _Source(), objectives=_Registry(), masters=masters, scheduler=scheduler
    )


def test_reproduces_N02() -> None:
    """W=100: step 1 records lr/100 and moves the weights by about lr/100."""
    model = tiny()
    built = _built(model)
    before = [p.detach().clone() for p in model.parameters()]
    outcome = _step(model, built)
    assert outcome.learning_rate == pytest.approx(LR / W, rel=1e-12)
    moves = torch.cat(
        [(p.detach() - b).abs().flatten() for p, b in zip(model.parameters(), before, strict=True)]
    )
    # Adam's first step moves each entry by ~lr regardless of gradient scale.
    assert float(moves.median()) == pytest.approx(LR / W, rel=0.05)


def test_the_schedule_reaches_lr_at_W_then_stays() -> None:
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=LR)
    scheduler = optimizer_module.warmup_scheduler(optimizer, 4)
    rates = []
    for _ in range(6):
        rates.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([LR / 4, LR / 2, 3 * LR / 4, LR, LR, LR])


def test_no_warmup_is_the_full_rate_from_step_1() -> None:
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=LR)
    assert optimizer_module.warmup_scheduler(optimizer, 0).get_last_lr() == [LR]


def test_a_resume_at_step_50_continues_at_51_over_100() -> None:
    """Scheduler state restored into a fresh optimizer continues the ramp."""
    model = tiny()
    built = _built(model)
    for _ in range(50):
        _step(model, built)
    saved = built[2].state_dict()

    resumed = _built(tiny())
    resumed[2].load_state_dict(saved)
    outcome = _step(model, resumed)
    assert outcome.learning_rate == pytest.approx(51 / 100 * LR, rel=1e-12)


def test_the_step_record_writes_the_rate_the_update_used(tmp_path: Path) -> None:
    """NC: write ``cfg.learning_rate`` in the record and this is red."""
    from tests.support.jobs import insert_run, memory_engine, session_for

    model = tiny()
    outcome = _step(model, _built(model))
    engine = memory_engine()
    with session_for(engine) as session:
        insert_run(session, "run-warm", status="running")
    writer = StepWriter(run_id="run-warm", log_root=tmp_path)
    with session_for(engine) as session:
        record = writer.write(session=session, step=1, outcome=outcome, cfg=CFG)
    assert record["learning_rate"] == pytest.approx(LR / W, rel=1e-12)
    assert record["learning_rate"] != CFG.learning_rate
