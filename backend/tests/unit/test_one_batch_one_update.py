"""One batch, one update (FR-028.9, F-07).

The clip-free objective is only safe while the policy that sampled a batch is the policy that
is updated, i.e. one optimizer update per drawn batch. Pinned through the production step with
a counting source and a counting optimizer. NC: call ``optimizer.step()`` twice in the update.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from training import optimizer as optimizer_module
from training.master_weights import MasterWeights
from training.run_config import RunConfig
from training.step import run_one

CFG = RunConfig(learning_rate=1e-3, warmup_steps=0, batch_size=1, optimizer_state_precision="32bit")


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(3))

    def gradient_checkpointing_enable(self) -> None:
        pass


class _Batch:
    objective = "lin"

    def __init__(self, index: int) -> None:
        self.x = torch.full((3,), float(index + 1))
        self.record = {"batch_sha256": hashlib.sha256(str(index).encode()).hexdigest()}


class _Objective:
    name = "lin"

    def loss(self, model: Any, batch: _Batch) -> Any:
        return (model.w * batch.x).sum()


class _Registry:
    def get(self, name: str) -> Any:
        return _Objective()


class _CountingSource:
    def __init__(self) -> None:
        self.drawn = 0

    def next(self) -> _Batch:
        batch = _Batch(self.drawn)
        self.drawn += 1
        return batch


def test_three_steps_are_three_batches_three_updates_three_hashes() -> None:
    model = _Model()
    masters = MasterWeights(model)
    optimizer, _ = optimizer_module.build(model, CFG, masters=masters)
    scheduler = optimizer_module.warmup_scheduler(optimizer, 0)
    updates = 0
    real_step = optimizer.step

    def counting_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal updates
        updates += 1
        return real_step(*args, **kwargs)

    optimizer.step = counting_step  # type: ignore[method-assign]
    source = _CountingSource()
    hashes = [
        run_one(
            model, optimizer, source, objectives=_Registry(), masters=masters, scheduler=scheduler
        ).batch_sha256
        for _ in range(3)
    ]
    assert source.drawn == 3
    assert updates == 3
    assert len(set(hashes)) == 3 and None not in hashes
