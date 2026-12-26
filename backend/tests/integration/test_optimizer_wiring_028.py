"""Feature 028's optimizer wiring in ``drive_run`` (FR-028.11, FR-028.12; FTASKS 6.2, 6.3).

Each test fails when one production line is removed: the masters construction and its hand-off
to ``build``, the warmup scheduler's construction and hand-off to the step, the scheduler and
masters in the trainer-state save, their hand-off to the restore, and the attach-path refusal
for half-precision parameters (OQ-4). Payload and call count, not "was called".
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from core.errors import Refusal
from tests.integration.test_step_loop import CFG, RECORD, RUN, drive, rig  # noqa: F401
from tests.support.fake_schedule import ConstantSchedule
from training import run_log, tasks, trainer_state
from training.acquisition.base import AcquiredModel
from training.master_weights import MasterWeights


def _spy_build(rig: Any, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:  # noqa: F811
    calls: list[dict[str, Any]] = []
    real = tasks.optimizer_module.build

    def spy(module: Any, cfg: Any, **kwargs: Any) -> Any:
        calls.append({"module": module, **kwargs})
        return real(module, cfg, **kwargs)

    monkeypatch.setattr(tasks.optimizer_module, "build", spy)
    return calls


def test_the_optimizer_is_built_over_the_runs_masters(rig, monkeypatch) -> None:  # noqa: F811
    calls = _spy_build(rig, monkeypatch)
    drive(rig, max_steps=1)
    assert len(calls) == 1
    assert calls[0]["module"] is rig["model"]
    assert isinstance(calls[0]["masters"], MasterWeights)


def test_the_warmup_scheduler_is_built_and_drives_the_recorded_rate(
    rig, monkeypatch  # noqa: F811
) -> None:
    built: list[tuple[Any, int]] = []

    def spy(optimizer: Any, warmup_steps: int) -> ConstantSchedule:
        built.append((optimizer, warmup_steps))
        return ConstantSchedule(3e-7)

    monkeypatch.setattr(tasks.optimizer_module, "warmup_scheduler", spy)
    drive(rig, max_steps=2)
    assert built == [(rig["optimizer"], CFG.warmup_steps)]
    log = run_log.run_log_path(tasks.run_log_root(rig["log_root"].parent), RUN)
    rates = [b["learning_rate"] for b in run_log.read_blocks(log, block="step")]
    assert rates == [3e-7, 3e-7]


def test_the_save_writes_the_scheduler_and_the_masters(rig, monkeypatch) -> None:  # noqa: F811
    schedules: list[ConstantSchedule] = []

    def make(optimizer: Any, warmup_steps: int) -> ConstantSchedule:
        schedules.append(ConstantSchedule(1e-5))
        return schedules[-1]

    monkeypatch.setattr(tasks.optimizer_module, "warmup_scheduler", make)
    writes: list[dict[str, Any]] = []
    real = trainer_state.write

    def spy(**kwargs: Any) -> Any:
        writes.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(tasks.trainer_state, "write", spy)
    drive(rig, max_steps=2, save_every=2)
    assert len(writes) == 1
    assert writes[0]["scheduler"] is schedules[0]
    assert isinstance(writes[0]["masters"], MasterWeights)


def test_the_restore_is_handed_the_masters_and_the_scheduler(
    rig, monkeypatch  # noqa: F811
) -> None:
    schedules: list[ConstantSchedule] = []

    def make(optimizer: Any, warmup_steps: int) -> ConstantSchedule:
        schedules.append(ConstantSchedule(1e-5))
        return schedules[-1]

    monkeypatch.setattr(tasks.optimizer_module, "warmup_scheduler", make)
    monkeypatch.setattr(tasks, "planned_restore_step", lambda report: 4)
    restores: list[dict[str, Any]] = []

    def restore(optimizer: Any, identity: Any, **kwargs: Any) -> Any:
        restores.append(kwargs)
        return identity

    monkeypatch.setattr(tasks, "restore_optimizer_state", restore)
    drive(rig, max_steps=1)
    assert len(restores) == 1
    assert restores[0]["step"] == 4
    assert restores[0]["scheduler"] is schedules[0]
    assert isinstance(restores[0]["masters"], MasterWeights)


class _HalfModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        self.config = type("C", (), {"use_cache": True})()

    def gradient_checkpointing_enable(self) -> None:
        pass


def test_the_attach_path_refuses_half_precision_parameters(rig, monkeypatch) -> None:  # noqa: F811
    """OQ-4: no FP32 masters on the attach path yet, so a bf16 resident model refuses."""
    stepper_calls: list[Any] = []
    model = _HalfModel()
    monkeypatch.setattr(
        tasks,
        "acquire_for_run",
        lambda spec: AcquiredModel(
            model, rig["tokenizer"], RECORD, stepper=lambda *a, **k: stepper_calls.append(a)
        ),
    )
    with pytest.raises(Refusal) as caught:
        drive(rig, max_steps=1)
    assert caught.value.code == "fp32_master_weights_absent"
    assert caught.value.details["non_fp32_parameters"] == 1
    assert stepper_calls == []
