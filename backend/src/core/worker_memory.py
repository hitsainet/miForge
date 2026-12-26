"""What GPU memory each miForge worker process itself holds  (2026-12-24, defect 6).

The budget guard (``training.budget_guard.ComputedBudgetGuard``) runs in the API process and
reads a card's FREE memory from ``nvidia-smi``. It cannot see *who* holds the rest - and the
usual holder is miForge's own ``train`` worker: after a save-base task it kept 15.8 GB reserved
and validation refused ``budget_exceeded`` at 8.38 GiB free with no explanation.

So each worker reports its own CUDA memory - ``torch.cuda.memory_reserved`` and
``memory_allocated`` per card, keyed by the card's UUID - to one short-lived Redis key per
worker, after every task and on a 30 s heartbeat. The guard reads those keys when it refuses
and names the holder in the refusal. Redis is never a store of record (ADR-003): the key
expires on its own (:data:`TTL_SECONDS`), so a worker that died stops being blamed.

Reading and writing never raise: a report that cannot be made, or read, leaves the refusal as
it was, never fails a task or a validation.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

#: One key per worker process: ``miforge:worker-cuda:<reporter>``.
KEY_PREFIX = "miforge:worker-cuda:"
#: A report older than this is gone: three missed heartbeats.
TTL_SECONDS = 90
#: How often an idle worker re-reports (it holds memory while idle, which is the case here).
HEARTBEAT_SECONDS = 30.0
GIB = 1024**3

#: The task this worker process is running now, or ``None`` when idle: set in ``task_prerun``,
#: cleared in ``task_postrun`` (``workers/celery_app.py``). Written into every report so a
#: refusal never advises restarting a worker that is mid-task (review, 2026-12-24).
_busy: dict[str, Any] | None = None
_busy_lock = threading.Lock()

#: The tasks that write what ``POST /reindex`` rebuilds (checkpoints, adapters, run logs, fold
#: records). A reindex beside one would delete rows the task is about to need or index a
#: half-written directory, so ``services.reindex`` refuses ``runs_active`` while one runs.
#: Literals, not imports (this module must stay light); a test pins them to the task modules.
INDEX_WRITING_TASKS = frozenset(
    {
        "miforge.train.run_step_loop",
        "miforge.train.save_base_checkpoint",
        "miforge.train.merge_adapter",
        "miforge.fold.write",
    }
)


def mark_busy(task_name: str | None, task_id: str | None = None) -> None:
    """Record that this process started ``task_name`` (``task_prerun``)."""
    global _busy
    with _busy_lock:
        _busy = {"task": task_name or "unknown", "task_id": task_id}


def mark_idle() -> None:
    """Record that this process finished its task (``task_postrun``)."""
    global _busy
    with _busy_lock:
        _busy = None


def current_task() -> dict[str, Any] | None:
    """``{task, task_id}`` while a task runs here, else ``None``."""
    with _busy_lock:
        return None if _busy is None else dict(_busy)


def _redis(client: Any = None) -> Any:
    if client is not None:
        return client
    import redis

    from core.config import get_settings

    return redis.Redis.from_url(
        get_settings().redis_url, socket_connect_timeout=2, socket_timeout=2
    )


def measure() -> list[dict[str, Any]]:
    """This process's CUDA memory per card it initialised; ``[]`` when it never used CUDA.

    Reads torch only when it is ALREADY imported: a worker that never touched a model holds no
    CUDA memory, and importing torch to say so would cost seconds and a CUDA context.
    """
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    try:
        if cuda is None or not cuda.is_available() or not cuda.is_initialized():
            return []
        held: list[dict[str, Any]] = []
        for index in range(cuda.device_count()):
            reserved = int(cuda.memory_reserved(index))
            if reserved <= 0:
                continue
            uuid: str | None
            try:
                raw = str(cuda.get_device_properties(index).uuid)
                uuid = raw if raw.startswith("GPU-") else f"GPU-{raw}"
            except Exception:  # an older torch has no uuid property
                uuid = None
            held.append(
                {
                    "index": index,
                    "gpu_uuid": uuid,
                    "reserved_bytes": reserved,
                    "allocated_bytes": int(cuda.memory_allocated(index)),
                }
            )
        return held
    except Exception as exc:  # a broken driver must not fail the task it reports on
        log.warning("worker cuda memory not read", extra={"code": "worker_memory_read_failed"})
        log.debug("worker cuda memory read error", exc_info=exc)
        return []


def report(reporter: str, *, client: Any = None, held: list[dict[str, Any]] | None = None) -> None:
    """Write (or clear) this worker's key. Never raises."""
    try:
        entries = measure() if held is None else held
        busy = current_task()
        redis_client = _redis(client)
        key = KEY_PREFIX + reporter
        if not entries and busy is None:
            redis_client.delete(key)
            return
        redis_client.set(
            key,
            json.dumps(
                {
                    "reporter": reporter,
                    "pid": os.getpid(),
                    "at": time.time(),
                    "cards": entries,
                    # A busy worker reports even when it holds no CUDA memory: the reindex
                    # gate reads it to refuse `runs_active` beside a save, merge or fold.
                    "busy": busy is not None,
                    "task": None if busy is None else busy.get("task"),
                }
            ),
            ex=TTL_SECONDS,
        )
    except Exception as exc:
        log.warning(
            "worker cuda memory not reported", extra={"code": "worker_memory_report_failed"}
        )
        log.debug("worker cuda memory report error", exc_info=exc)


def held_on(gpu_uuid: str, *, client: Any = None) -> list[dict[str, Any]]:
    """Every live worker report of memory held on ``gpu_uuid``: ``[{reporter, reserved_bytes,
    allocated_bytes}]``. A report with no card UUID (an older torch) counts for every card.
    ``[]`` when nothing is reported or Redis cannot be read."""
    try:
        redis_client = _redis(client)
        found: list[dict[str, Any]] = []
        for key in redis_client.scan_iter(match=KEY_PREFIX + "*", count=100):
            raw = redis_client.get(key)
            if raw is None:
                continue
            doc = json.loads(raw)
            for card in doc.get("cards") or ():
                if card.get("gpu_uuid") not in (None, gpu_uuid):
                    continue
                found.append(
                    {
                        "reporter": str(doc.get("reporter")),
                        "reserved_bytes": int(card.get("reserved_bytes") or 0),
                        "allocated_bytes": int(card.get("allocated_bytes") or 0),
                        "busy": bool(doc.get("busy")),
                        "task": doc.get("task"),
                    }
                )
        return found
    except Exception as exc:
        log.warning(
            "worker cuda memory not read back", extra={"code": "worker_memory_lookup_failed"}
        )
        log.debug("worker cuda memory lookup error", exc_info=exc)
        return []


def busy_tasks(*, client: Any = None) -> list[dict[str, Any]]:
    """Every live worker report that says a task is running: ``[{reporter, task}]``.

    ``[]`` when none is, or Redis cannot be read (logged; the caller decides what that means).
    """
    try:
        redis_client = _redis(client)
        found: list[dict[str, Any]] = []
        for key in redis_client.scan_iter(match=KEY_PREFIX + "*", count=100):
            raw = redis_client.get(key)
            if raw is None:
                continue
            doc = json.loads(raw)
            if doc.get("busy"):
                found.append({"reporter": str(doc.get("reporter")), "task": doc.get("task")})
        return found
    except Exception as exc:
        log.warning(
            "worker busy state not read back", extra={"code": "worker_memory_lookup_failed"}
        )
        log.debug("worker busy state lookup error", exc_info=exc)
        return []


def _amount(h: dict[str, Any]) -> str:
    return (
        f"{round(h['reserved_bytes'] / GIB, 2)} GiB "
        f"({round(h['allocated_bytes'] / GIB, 2)} GiB in use)"
    )


def held_sentence(held: list[dict[str, Any]]) -> str:
    """The refusal's sentence naming the holder(s) and the fix; ``""`` for none.

    A worker that reports a running task is NEVER advised to be restarted: that would kill the
    task (a run, a save, a merge) mid-write. Restart advice is given only for idle holders.
    """
    holders = [h for h in held if h["reserved_bytes"] > 0]
    if not holders:
        return ""
    busy = [h for h in holders if h.get("busy")]
    idle = [h for h in holders if not h.get("busy")]
    sentence = " Of the memory not free,"
    if busy:
        parts = ", ".join(
            f"the miForge worker {h['reporter']} holds {_amount(h)} while running a task"
            f" ({h.get('task') or 'name not reported'})"
            for h in busy
        )
        sentence += (
            f" {parts} on this card. That worker is running a task and must not be restarted: "
            "wait for the task to finish (its memory is released after it), then validate again."
        )
    if idle:
        parts = ", ".join(f"the miForge worker {h['reporter']} holds {_amount(h)}" for h in idle)
        sentence += (
            f" {parts} on this card, left from its last task. That worker is idle: restart it "
            "(its container or pod) to release it, then validate again."
        )
    return sentence


def release_cached() -> None:
    """Return the CUDA caching allocator's unused blocks to the driver. Never raises.

    Called after every task: a finished task's tensors are gone, but the allocator keeps their
    blocks reserved for the next allocation in this process, which no other process can use.
    """
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    try:
        if cuda is not None and cuda.is_available() and cuda.is_initialized():
            import gc

            gc.collect()
            cuda.empty_cache()
    except Exception as exc:
        log.debug("cuda cache not released", exc_info=exc)


class Heartbeat:
    """Re-report every :data:`HEARTBEAT_SECONDS` from a daemon thread (an idle worker holds
    memory too, and the key would expire between tasks)."""

    def __init__(
        self,
        reporter: str,
        *,
        interval: float = HEARTBEAT_SECONDS,
        report_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.reporter = reporter
        self.interval = interval
        self.report_fn = report_fn or report
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self) -> Heartbeat:
        self.thread = threading.Thread(target=self._loop, name="miforge-worker-memory", daemon=True)
        self.thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.report_fn(self.reporter)
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


_heartbeat: Heartbeat | None = None


def start_heartbeat(reporter: str) -> Heartbeat:
    """Start this process's heartbeat once; a second call returns the running one."""
    global _heartbeat
    if _heartbeat is None or _heartbeat.thread is None or not _heartbeat.thread.is_alive():
        _heartbeat = Heartbeat(reporter).start()
    return _heartbeat


__all__ = [
    "INDEX_WRITING_TASKS",
    "busy_tasks",
    "current_task",
    "held_on",
    "held_sentence",
    "mark_busy",
    "mark_idle",
    "measure",
    "release_cached",
    "report",
    "start_heartbeat",
]
