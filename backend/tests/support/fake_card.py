"""A CUDA card that is not there (debt items 8 and 9, 2026-12-27).

``wsp.practice_device.select`` answers one card by UUID, and :class:`DevicePractice` runs on
torch's CPU device with a fixed budget, so the card path (lease, scoring, the recorded device) runs
end to end on a machine with no GPU. The lease is the REAL one (``workers.lease``), so a card held
by another holder is held exactly as a training run holds it. ``budget_bytes`` set small makes
every row too wide for the card (``wsp_measure_device_memory_insufficient``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

UUID = "GPU-0f0f0f0f-1111-2222-3333-444444444444"
NAME = "Test Card"


@dataclass
class FakeCard:
    budget_bytes: int = 1 << 40
    #: DevicePractice instances made (the card actually scored).
    built: int = 0

    def record(self) -> dict[str, Any]:
        return {"kind": "cuda", "gpu_uuid": UUID, "name": NAME}


def install(monkeypatch: pytest.MonkeyPatch, card: FakeCard | None = None) -> FakeCard:
    import torch

    from wsp import practice_device

    made = card or FakeCard()
    device = practice_device.MeasureDevice("cuda", UUID, NAME, 0)
    monkeypatch.setattr(practice_device, "select", lambda request: device)
    real = practice_device.DevicePractice

    class OnHostCpu(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("torch_device", torch.device("cpu"))
            kwargs.setdefault("budget_bytes", made.budget_bytes)
            super().__init__(*args, **kwargs)
            made.built += 1

    monkeypatch.setattr(practice_device, "DevicePractice", OnHostCpu)
    return made


def spy_lease(
    monkeypatch: pytest.MonkeyPatch, *, held_by: str | None = None
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Record every lease taken and released (``(holder, gpu_uuid)``). ``held_by`` makes the card
    held by another holder: every acquire refuses ``gpu_lease_held`` as the real lease does. (The
    real lease cannot run here: SQLite locks the whole file while the intake's own session
    writes, which PostgreSQL does not.)"""
    from core.errors import refuse
    from workers import lease

    taken: list[tuple[str, str]] = []
    freed: list[tuple[str, str]] = []

    def acquire(session: Any, holder: str, *args: Any, **kwargs: Any) -> None:
        taken.append((holder, kwargs["device"].uuid))
        if held_by is not None:
            raise refuse("gpu_lease_held", f"Device {UUID} is leased to run {held_by}.")

    def release(session: Any, holder: str, gpu_uuid: str, **kwargs: Any) -> bool:
        freed.append((holder, gpu_uuid))
        return True

    monkeypatch.setattr(lease, "acquire", acquire)
    monkeypatch.setattr(lease, "release", release)
    return taken, freed
