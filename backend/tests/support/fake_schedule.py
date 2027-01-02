"""A constant learning-rate schedule for rigs whose optimizer is a fake (feature 028).

``drive_run`` builds a warmup ``LambdaLR`` over the optimizer it was handed (FR-028.12), and
``LambdaLR`` needs a real ``torch.optim.Optimizer``. Rigs that substitute
``optimizer_module.build`` with a counting fake substitute ``warmup_scheduler`` with this too,
so the step still reads a rate (the configured one) and the trainer state still saves one.
The warmup itself is exercised against real tensors in ``tests/unit/test_warmup.py``.
"""

from __future__ import annotations

from typing import Any


class ConstantSchedule:
    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate
        self.steps = 0

    def get_last_lr(self) -> list[float]:
        return [self.learning_rate]

    def step(self) -> None:
        self.steps += 1

    def state_dict(self) -> dict[str, Any]:
        return {"steps": self.steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.steps = int(state["steps"])


def constant(optimizer: Any, warmup_steps: int, *, learning_rate: float = 1e-5) -> Any:
    """A drop-in for ``training.optimizer.warmup_scheduler``."""
    del optimizer, warmup_steps
    return ConstantSchedule(learning_rate)
