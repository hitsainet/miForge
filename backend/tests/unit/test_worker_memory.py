"""Defect 6 (2026-12-24): the budget refusal names GPU memory a miForge worker itself holds.

Live: after a save-base task the train worker held 15.8 GB and validation refused
``budget_exceeded`` at 8.38 GiB free with no explanation. Each worker now reports its held CUDA
memory to a short-lived Redis key after every task and on a heartbeat; the guard reads the keys
when it refuses. Each test asserts the payload and the call count, and the signal receivers are
read from the LIVE registry (removing a ``connect`` line turns this red).
"""

from __future__ import annotations

import json
import sys
import weakref
from types import SimpleNamespace
from typing import Any

import pytest

from core import worker_memory
from core.errors import Refusal

GIB = 1024**3
UUID = "GPU-247aa582-0d1b-e161-8156-983ed1fefc57"


class FakeRedis:
    """The five calls the module makes, over a dict."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ttl: dict[str, int] = {}

    def set(self, key: str, value: str, ex: int) -> None:
        self.data[key], self.ttl[key] = value, ex

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def delete(self, key: str) -> None:
        self.data.pop(key, None)

    def scan_iter(self, match: str, count: int) -> list[str]:
        prefix = match.rstrip("*")
        return [k for k in self.data if k.startswith(prefix)]


class FakeCuda:
    def __init__(self, reserved: list[int], allocated: list[int], uuids: list[str]) -> None:
        self.reserved, self.allocated, self.uuids = reserved, allocated, uuids
        self.emptied = 0

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def device_count(self) -> int:
        return len(self.reserved)

    def memory_reserved(self, i: int) -> int:
        return self.reserved[i]

    def memory_allocated(self, i: int) -> int:
        return self.allocated[i]

    def get_device_properties(self, i: int) -> Any:
        return SimpleNamespace(uuid=self.uuids[i])

    def empty_cache(self) -> None:
        self.emptied += 1


@pytest.fixture
def cuda(monkeypatch: pytest.MonkeyPatch) -> FakeCuda:
    fake = FakeCuda(
        [int(15.8 * GIB), 0], [int(0.5 * GIB), 0], [UUID[4:], "f47ba814-49a2-603f-3595"]
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake))
    return fake


def test_measure_reports_each_card_holding_memory_by_uuid(cuda: FakeCuda) -> None:
    assert worker_memory.measure() == [
        {
            "index": 0,
            "gpu_uuid": UUID,
            "reserved_bytes": int(15.8 * GIB),
            "allocated_bytes": int(0.5 * GIB),
        }
    ]


def test_a_worker_that_never_imported_torch_reports_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert worker_memory.measure() == []


def test_report_then_held_on_round_trips_and_names_the_worker(cuda: FakeCuda) -> None:
    redis = FakeRedis()
    worker_memory.report("train@pod-1", client=redis)
    (key,) = redis.data
    assert key == "miforge:worker-cuda:train@pod-1"
    assert redis.ttl[key] == worker_memory.TTL_SECONDS
    assert json.loads(redis.data[key])["reporter"] == "train@pod-1"
    held = worker_memory.held_on(UUID, client=redis)
    assert held == [
        {
            "reporter": "train@pod-1",
            "reserved_bytes": int(15.8 * GIB),
            "allocated_bytes": int(0.5 * GIB),
            "busy": False,
            "task": None,
        }
    ]
    assert worker_memory.held_on("GPU-other", client=redis) == []


def test_a_worker_holding_nothing_clears_its_key(cuda: FakeCuda) -> None:
    redis = FakeRedis()
    worker_memory.report("train@pod-1", client=redis)
    cuda.reserved = [0, 0]
    worker_memory.report("train@pod-1", client=redis)
    assert redis.data == {}


def test_the_sentence_names_holder_amount_and_fix() -> None:
    text = worker_memory.held_sentence(
        [{"reporter": "train@pod-1", "reserved_bytes": int(15.8 * GIB), "allocated_bytes": 0}]
    )
    assert "the miForge worker train@pod-1 holds 15.8 GiB" in text
    assert "That worker is idle: restart it" in text
    assert worker_memory.held_sentence([]) == ""


def test_the_budget_refusal_names_the_worker_holding_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.test_budget_guard import CFG, _create_spec, card
    from training import budget_guard

    asked: list[str] = []

    def held_on(uuid: str) -> list[dict[str, Any]]:
        asked.append(uuid)
        return [
            {
                "reporter": "train@pod-1",
                "reserved_bytes": int(15.8 * GIB),
                "allocated_bytes": int(0.4 * GIB),
            }
        ]

    monkeypatch.setattr(budget_guard.worker_memory, "held_on", held_on)
    device = card(4)
    with pytest.raises(Refusal) as caught:
        budget_guard.ComputedBudgetGuard(device).check(_create_spec(), CFG)
    assert caught.value.code == "budget_exceeded"
    assert asked == [device.uuid], "the guard must ask about exactly its own card, once"
    assert "the miForge worker train@pod-1 holds 15.8 GiB" in caught.value.message
    assert caught.value.details["worker_held"] == [
        {
            "reporter": "train@pod-1",
            "reserved_gib": 15.8,
            "allocated_gib": 0.4,
            "busy": False,
            "task": None,
        }
    ]
    assert "restart a miForge worker" in caught.value.details["fix"]


def test_after_every_task_the_worker_releases_its_cache_and_reports(
    cuda: FakeCuda, monkeypatch: pytest.MonkeyPatch
) -> None:
    from workers import celery_app

    reported: list[str] = []
    monkeypatch.setattr(worker_memory, "report", lambda reporter: reported.append(reporter))
    monkeypatch.setattr(celery_app, "_WORKER_REPORTER", "train@pod-1")
    celery_app.worker_memory_after_task()
    assert cuda.emptied == 1
    assert reported == ["train@pod-1"]


def test_worker_ready_starts_the_heartbeat_under_the_node_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from workers import celery_app

    started: list[str] = []
    monkeypatch.setattr(worker_memory, "start_heartbeat", lambda reporter: started.append(reporter))
    celery_app.worker_memory_worker_ready(sender=SimpleNamespace(hostname="train@pod-1"))
    assert started == ["train@pod-1"]


def _live(signal: Any) -> list[Any]:
    return [ref() if isinstance(ref, weakref.ReferenceType) else ref for _, ref in signal.receivers]


def test_the_two_receivers_are_connected_in_the_live_registry() -> None:
    from celery.signals import task_postrun, worker_ready

    from workers import celery_app

    assert celery_app.worker_memory_after_task in _live(task_postrun)
    assert celery_app.worker_memory_worker_ready in _live(worker_ready)


# ── review finding 3 (2026-12-24): never advise restarting a worker that is mid-task ────────


@pytest.fixture
def idle() -> Any:
    worker_memory.mark_idle()
    yield
    worker_memory.mark_idle()


def test_a_busy_holder_is_named_with_its_task_and_never_told_to_restart() -> None:
    text = worker_memory.held_sentence(
        [
            {
                "reporter": "train@pod-1",
                "reserved_bytes": int(15.8 * GIB),
                "allocated_bytes": int(9 * GIB),
                "busy": True,
                "task": "miforge.train.save_base_checkpoint",
            }
        ]
    )
    assert "running a task (miforge.train.save_base_checkpoint)" in text
    assert "must not be restarted" in text
    assert "restart" not in text.replace("must not be restarted", "").lower(), text


def test_idle_and_busy_holders_each_get_their_own_advice() -> None:
    text = worker_memory.held_sentence(
        [
            {"reporter": "a", "reserved_bytes": GIB, "allocated_bytes": 0, "busy": True},
            {"reporter": "b", "reserved_bytes": GIB, "allocated_bytes": 0, "busy": False},
        ]
    )
    assert "a holds 1.0 GiB (0.0 GiB in use) while running a task (name not reported)" in text
    assert "b holds 1.0 GiB (0.0 GiB in use) on this card, left from its last task" in text
    assert "That worker is idle: restart it" in text


def test_the_report_carries_the_busy_task_and_the_heartbeat_resends_it(
    cuda: FakeCuda, idle: Any
) -> None:
    redis = FakeRedis()
    worker_memory.mark_busy("miforge.train.merge_adapter", "t-1")
    worker_memory.report("train@pod-1", client=redis)
    held = worker_memory.held_on(UUID, client=redis)
    assert [(h["busy"], h["task"]) for h in held] == [(True, "miforge.train.merge_adapter")]
    beat = worker_memory.Heartbeat(
        "train@pod-1", report_fn=lambda r: worker_memory.report(r, client=redis)
    )
    redis.data.clear()
    beat.report_fn(beat.reporter)
    assert json.loads(redis.data["miforge:worker-cuda:train@pod-1"])["task"] == (
        "miforge.train.merge_adapter"
    )
    worker_memory.mark_idle()
    worker_memory.report("train@pod-1", client=redis)
    assert [(h["busy"], h["task"]) for h in worker_memory.held_on(UUID, client=redis)] == [
        (False, None)
    ]


def test_a_busy_worker_holding_no_cuda_still_reports_its_task(
    monkeypatch: pytest.MonkeyPatch, idle: Any
) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    redis = FakeRedis()
    worker_memory.mark_busy("miforge.fold.write")
    worker_memory.report("fold@pod-1", client=redis)
    assert worker_memory.busy_tasks(client=redis) == [
        {"reporter": "fold@pod-1", "task": "miforge.fold.write"}
    ]
    worker_memory.mark_idle()
    worker_memory.report("fold@pod-1", client=redis)
    assert redis.data == {} and worker_memory.busy_tasks(client=redis) == []


def test_prerun_marks_busy_and_reports_postrun_clears_it(
    cuda: FakeCuda, monkeypatch: pytest.MonkeyPatch, idle: Any
) -> None:
    from workers import celery_app

    seen: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        worker_memory,
        "report",
        lambda reporter: seen.append((reporter, worker_memory.current_task())),
    )
    monkeypatch.setattr(celery_app, "_WORKER_REPORTER", "train@pod-1")
    celery_app.worker_memory_before_task(
        task_id="t-9", task=SimpleNamespace(name="miforge.train.save_base_checkpoint")
    )
    celery_app.worker_memory_after_task()
    assert seen == [
        ("train@pod-1", {"task": "miforge.train.save_base_checkpoint", "task_id": "t-9"}),
        ("train@pod-1", None),
    ]


def test_the_prerun_receiver_is_connected_in_the_live_registry() -> None:
    from celery.signals import task_prerun

    from workers import celery_app

    assert celery_app.worker_memory_before_task in _live(task_prerun)


def test_the_budget_refusal_for_a_busy_holder_does_not_advise_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.test_budget_guard import CFG, _create_spec, card
    from training import budget_guard

    monkeypatch.setattr(
        budget_guard.worker_memory,
        "held_on",
        lambda uuid: [
            {
                "reporter": "train@pod-1",
                "reserved_bytes": int(15.8 * GIB),
                "allocated_bytes": int(9 * GIB),
                "busy": True,
                "task": "miforge.train.run_step_loop",
            }
        ],
    )
    with pytest.raises(Refusal) as caught:
        budget_guard.ComputedBudgetGuard(card(4)).check(_create_spec(), CFG)
    message = caught.value.message
    assert "must not be restarted" in message and "idle: restart" not in message
    assert caught.value.details["worker_held"][0]["busy"] is True
    assert caught.value.details["worker_held"][0]["task"] == "miforge.train.run_step_loop"
