"""A finished run returns its GPU memory, on every exit  (found live, F11 window 2).

The train worker is a long-lived solo process. After a 1.2B attached run it still held 5.3 GB
(gradients, optimizer states, cache), so R-02.42's budget guard refused the next run on the
card. On a failure, the exception's traceback frames kept the run's locals alive as well.
Driven through the real task body (`run_step_loop.run`).
"""

from __future__ import annotations

import gc
import weakref
from contextlib import contextmanager
from typing import Any

import pytest

from training import run_driver, tasks


class _Big:
    pass


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import db.session as db_session

    calls: list[str] = []

    @contextmanager
    def scope():  # type: ignore[no-untyped-def]
        # A session whose reads find no run row: 017's run scope (`tasks._hub_scope`) reads
        # `mf_runs.hub_access` first, and no row leaves the fail-closed default.
        class _Session:
            def execute(self, *_: object) -> object:
                return type("Result", (), {"one_or_none": lambda self: None})()

        yield _Session()

    monkeypatch.setattr(db_session, "session_scope", scope)
    monkeypatch.setattr(tasks, "release_device_memory", lambda run_id=None: calls.append(run_id))
    return calls


def test_a_completed_run_releases_once(wired, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(run_driver, "drive_recorded_run", lambda *a, **k: {"status": "completed"})
    assert tasks.run_step_loop.run("r1")["status"] == "completed"
    assert wired == ["r1"]


def test_a_failed_run_releases_and_its_frames_no_longer_hold_the_run(wired, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ref: list[Any] = []

    def boom(*args: Any, **kwargs: Any) -> Any:
        model = _Big()  # stands in for the module, the optimizer, the gradients
        ref.append(weakref.ref(model))
        raise RuntimeError("the run failed")

    monkeypatch.setattr(run_driver, "drive_recorded_run", boom)
    with pytest.raises(RuntimeError) as caught:
        tasks.run_step_loop.run("r2")
    assert wired == ["r2"]
    gc.collect()
    assert ref[0]() is None, "the failure's traceback still holds the run's locals"
    assert caught.value is not None


# --- Every other train-queue task runs the same teardown (found live 2026-12-24) -------------
#
# After an 8B ``save_base_checkpoint`` the idle solo worker still held 15.8 GB: that task, and
# ``merge_adapter``, had no teardown at all, so the next run was refused ``budget_exceeded``.
# Driven through the real task bodies; the GPU work itself is doubled.


def _holding(ref: list[Any], outcome: BaseException | None) -> Any:
    def work(*args: Any, **kwargs: Any) -> Any:
        model = _Big()  # stands in for the loaded base
        ref.append(weakref.ref(model))
        if outcome is not None:
            raise outcome
        return {"ok": True}

    return work


@pytest.mark.parametrize("outcome", [None, RuntimeError("the save failed")])
def test_save_base_releases_on_every_exit(wired, monkeypatch, outcome) -> None:  # type: ignore[no-untyped-def]
    from services.checkpoints import save_base
    from workers import save_base_tasks

    ref: list[Any] = []
    monkeypatch.setattr(save_base, "save", _holding(ref, outcome))
    if outcome is None:
        assert save_base_tasks.save_base_checkpoint.run("/m", None, None, None) == {"ok": True}
    else:
        with pytest.raises(RuntimeError):
            save_base_tasks.save_base_checkpoint.run("/m", None, None, None)
    assert wired == ["save_base"], "save_base_checkpoint did not release the card"
    gc.collect()
    assert ref[0]() is None, "the save's locals are still alive after the task"


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
def test_merge_releases_on_every_exit(wired, monkeypatch, outcome) -> None:  # type: ignore[no-untyped-def]
    import db.session as db_session
    from services import merge_record, runtypes_service
    from workers import merge_tasks
    from workers.cancellation import RunCancelled

    @contextmanager
    def scope():  # type: ignore[no-untyped-def]
        class _Session:
            def commit(self) -> None: ...

            def rollback(self) -> None: ...

        yield _Session()

    monkeypatch.setattr(db_session, "session_scope", scope)
    admitted = {"name": "a", "step": 1, "base_checkpoint": "b"}
    monkeypatch.setattr(runtypes_service, "preflight_merge", lambda session, name: admitted)
    fake = type(
        "Outcome",
        (),
        {
            "outcome": "written",
            "adapter_name": "a",
            "base_checkpoint_name": "b",
            "result_checkpoint_name": "c",
            "parity_max_abs_logit_diff": 0.0,
            "parity_dtype": "float32",
        },
    )()
    monkeypatch.setattr(merge_record, "record", lambda *a, **k: None)
    monkeypatch.setattr(merge_record, "interrupted", lambda **k: fake)
    monkeypatch.setattr(merge_tasks, "_manifest_sha256", lambda *a: "0" * 64)
    monkeypatch.setattr(merge_tasks, "_record_the_interrupt", lambda *a, **k: None)
    ref: list[Any] = []

    def perform(*args: Any, **kwargs: Any) -> Any:
        model = _Big()
        ref.append(weakref.ref(model))
        if outcome == "failed":
            raise RuntimeError("the merge failed")
        if outcome == "cancelled":
            raise RunCancelled("r")
        return fake

    monkeypatch.setattr(merge_tasks, "_perform", perform)
    if outcome == "failed":
        with pytest.raises(RuntimeError):
            merge_tasks.merge_adapter.run("a", "r", 1)
    else:
        merge_tasks.merge_adapter.run("a", "r", 1)
    assert wired == ["r"], "merge_adapter did not release the card"
    gc.collect()
    assert ref[0]() is None, "the merge's locals are still alive after the task"


def test_release_collects_and_empties_the_allocator(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The body every teardown ends in: a collection, then the allocator's cache emptied."""
    import sys
    import types

    calls: list[str] = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: calls.append("empty_cache"),
        ipc_collect=lambda: calls.append("ipc_collect"),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(gc, "collect", lambda *a: calls.append("gc") or 0)
    tasks.release_device_memory("r")
    assert calls == ["gc", "empty_cache", "ipc_collect"]
