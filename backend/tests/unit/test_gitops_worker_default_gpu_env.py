"""worker-default sees the GPU node's cards (2026-12-27).

A WSP re-score (``miforge.wsp.rescore``, routed to ``default``) scores its selection-matched
controls on a card (``wsp/practice_device.py``); without these variables its container sees no card,
falls back to the numpy evaluator, and runs for hours on the CPU (live, 2026-12-26). Pinned like
worker-train's: every card visible (no ``nvidia.com/gpu`` request), ``utility`` for ``nvidia-smi``
(the UUID is read from it), and PCI bus order so a torch ordinal matches the card nvidia-smi lists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

yaml = pytest.importorskip("yaml")

PILOT = Path(__file__).resolve().parents[3] / "gitops" / "pilot"
GPU_ENV = {
    "NVIDIA_VISIBLE_DEVICES": "all",
    "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
}


def _containers() -> dict[str, dict[str, Any]]:
    docs = [d for d in yaml.safe_load_all((PILOT / "backend.yaml").read_text("utf-8")) if d]
    deployment = next(d for d in docs if d.get("kind") == "Deployment")
    return {c["name"]: c for c in deployment["spec"]["template"]["spec"]["containers"]}


def _env(container: dict[str, Any]) -> dict[str, Any]:
    return {e["name"]: e.get("value") for e in container.get("env", [])}


def test_the_rescore_queue_is_default() -> None:
    from workers.celery_app import QUEUE_DEFAULT, TASK_ROUTES

    assert TASK_ROUTES["miforge.wsp.rescore"] == {"queue": QUEUE_DEFAULT}
    command = _containers()["worker-default"]["command"]
    assert command[command.index("-Q") + 1] == QUEUE_DEFAULT


def test_worker_default_sees_every_card_like_worker_train() -> None:
    containers = _containers()
    default, train = _env(containers["worker-default"]), _env(containers["worker-train"])
    for name, value in GPU_ENV.items():
        assert default.get(name) == value, f"worker-default {name} must be {value!r}"
        assert default.get(name) == train.get(name)


def test_worker_default_requests_no_gpu_resource() -> None:
    resources = _containers()["worker-default"].get("resources", {})
    for part in ("requests", "limits"):
        assert "nvidia.com/gpu" not in (resources.get(part) or {})


def test_every_container_that_evaluates_sees_every_card() -> None:
    """2026-12-27 (operator: evaluate on the GPU too): ``POST /wsp/candidates/{id}/evaluate`` runs
    in ``api``; ``miforge.wsp.evaluate_requested`` and ``miforge.wsp.rescore`` run on ``default``.
    """
    from workers.celery_app import QUEUE_DEFAULT, TASK_ROUTES

    assert TASK_ROUTES["miforge.wsp.evaluate_requested"] == {"queue": QUEUE_DEFAULT}
    containers = _containers()
    for name in ("api", "worker-default"):
        env = _env(containers[name])
        for key, value in GPU_ENV.items():
            assert env.get(key) == value, f"{name} {key} must be {value!r}"
