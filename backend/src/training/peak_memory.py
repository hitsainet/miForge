"""Measured peak GPU memory for one run (operator decision 2026-12-20, "Measure, then refit").

The budget guard's activation coefficient (:mod:`training.activation_budget`) is provisional
until runs record what they actually used. This module resets the allocator's peak counters
when a run starts and reads them when it ends; ``training.run_driver`` stores the result on
``mf_runs.peak_memory_allocated_bytes`` / ``peak_memory_reserved_bytes``, and
``scripts/refit_activation_coefficient.py`` fits the coefficient from those rows.

``torch`` is read from ``sys.modules`` and never imported here: a process that has not
loaded torch has not touched a card, so there is nothing to reset or measure, and this
module stays importable on a machine with no card (ADR-023). The worker is a long-lived solo
process, so the reset at run start is what makes the figure this run's rather than the
largest of every run the process has held.

The figure is the maximum over the process's visible devices: a run is placed on one card,
and the others report what this process put on them, which is nothing.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PeakMemory:
    allocated_bytes: int
    reserved_bytes: int


def _cuda() -> Any | None:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    cuda = getattr(torch, "cuda", None)
    try:
        if cuda is None or not cuda.is_available() or not cuda.is_initialized():
            return None
    except Exception:  # a broken driver must not fail the run it is measuring
        return None
    return cuda


def reset() -> None:
    """Zero the peak counters on every visible device. A no-op without an initialised card."""
    cuda = _cuda()
    if cuda is None:
        return
    try:
        for index in range(cuda.device_count()):
            cuda.reset_peak_memory_stats(index)
    except Exception as exc:
        log.warning(
            "peak memory counters not reset",
            extra={"code": "peak_memory_reset_failed", "error": str(exc)},
        )


def read() -> PeakMemory | None:
    """The peaks since :func:`reset`, or ``None`` when no card was used (nothing measured)."""
    cuda = _cuda()
    if cuda is None:
        return None
    try:
        count = cuda.device_count()
        allocated = max((int(cuda.max_memory_allocated(i)) for i in range(count)), default=0)
        reserved = max((int(cuda.max_memory_reserved(i)) for i in range(count)), default=0)
    except Exception as exc:
        log.warning(
            "peak memory not read", extra={"code": "peak_memory_read_failed", "error": str(exc)}
        )
        return None
    return PeakMemory(allocated_bytes=allocated, reserved_bytes=reserved)
