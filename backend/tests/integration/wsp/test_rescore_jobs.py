"""A re-score is QUEUED and followed to its outcome (2026-12-26).

Live 2026-12-26 (~3:17 PM ET): ``POST /wsp/candidates/{id}/rescore`` rebuilt every head and called
miWorkbench's scorer inside the API request; uvicorn ran at ~3000 % CPU for minutes and the MCP
call timed out at 60 s with no progress anywhere. These tests run ``test_evaluate``'s world (the
real driver, intake, ``store`` and the fake scorer that validates every request against the
vendored contract) through the real app and the real worker function:

* the route answers 202 with a queued job, sends ``miforge.wsp.rescore`` exactly once with the job
  id alone, and scores NOTHING in the request (no scorer call, no verdict);
* the same settings while queued answer the same job and send nothing;
* the worker (``rescore_jobs.execute``, what the task runs) stores the verdict and marks the job
  done with its phase, counts and times; the same settings then answer 200 with that verdict;
* a scorer refusal marks the job failed with its code; a silent worker reads as interrupted;
* the job reads through ``GET /wsp/rescore-jobs/{id}`` and the candidate's re-score list.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, ClassVar

import pytest
import sqlalchemy as sa

from tests.integration.wsp.test_evaluate import Ev, _client, ev, scorer
from wsp import rescore_jobs, tasks
from wsp.practice_device import DevicePractice as _RealDevicePractice
from wsp.settings import get_wsp_settings

__all__ = ["ev"]


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    """Every ``miforge.wsp.rescore`` the route sends, as ``(args, kwargs)``."""
    out: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class Result:
        id = "celery-task-1"

    def delay(*args: Any, **kwargs: Any) -> Result:
        out.append((args, kwargs))
        return Result()

    monkeypatch.setattr(tasks.rescore_task, "delay", delay, raising=False)
    return out


def _settings() -> Any:
    return get_wsp_settings().model_copy(update={"miworkbench_api_url": "http://miworkbench.test"})


def _jobs(ev: Ev) -> list[dict[str, Any]]:
    with ev.world.engine.connect() as conn:
        rows = conn.execute(sa.text("SELECT job_id, state FROM mf_wsp_rescore_jobs")).all()
    return [{"job_id": r[0], "state": r[1]} for r in rows]


def _execute(ev: Ev, job_id: str, fake: Any) -> dict[str, Any]:
    return rescore_jobs.execute(
        job_id, ev.world.factory, settings=_settings(), transport=fake.transport(), heartbeat_s=60
    )


def test_the_route_queues_one_task_and_scores_nothing_in_the_request(
    ev: Ev, sent: list[Any]
) -> None:
    cid, sha = ev.candidate()
    fake = scorer(ev)
    client, _ = _client(ev)
    answer = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300})
    assert answer.status_code == 202, answer.text
    job = answer.json()
    assert job["state"] == "queued" and job["queued"] is True and job["deduplicated"] is False
    assert job["job_id"].startswith("wsprj_") and job["task_id"] == "celery-task-1"
    assert job["settings"] == {"B": 300} and job["of_request_sha256"] == sha
    assert job["verdict_id"] is None and job["progress"] is None
    assert job["next_steps"][0]["tool"] == "forge_wsp_get_rescore"
    assert job["next_steps"][0]["args"] == {"job_id": job["job_id"]}
    # Exactly one task, carrying the job id and nothing else.
    assert sent == [((job["job_id"],), {})]
    # Nothing was scored in the request.
    assert fake.calls == 0 and ev.verdicts() == 0
    assert _jobs(ev) == [{"job_id": job["job_id"], "state": "queued"}]


def test_the_same_settings_while_queued_answer_the_same_job(ev: Ev, sent: list[Any]) -> None:
    cid, _ = ev.candidate()
    client, _ = _client(ev)
    one = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    two = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300})
    assert two.status_code == 202
    assert two.json()["job_id"] == one["job_id"] and two.json()["deduplicated"] is True
    assert len(sent) == 1
    other = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 310}).json()
    assert other["job_id"] != one["job_id"] and len(sent) == 2


def test_a_bad_setting_is_refused_and_queues_nothing(ev: Ev, sent: list[Any]) -> None:
    cid, _ = ev.candidate()
    client, _ = _client(ev)
    answer = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 50})
    assert answer.status_code == 400, answer.text
    assert answer.json()["error"]["code"] == "validation_failed"
    assert sent == [] and _jobs(ev) == []


def test_the_worker_stores_the_verdict_and_marks_the_job_done(ev: Ev, sent: list[Any]) -> None:
    cid, sha = ev.candidate()
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(
        f"/api/v1/wsp/candidates/{cid}/rescore", json={"min_gain_pp": 40.0, "B": 300}
    ).json()
    outcome = _execute(ev, job["job_id"], fake)
    assert outcome["outcome"] == "done"
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "done" and got["phase"] == "done"
    assert got["verdict_id"] == outcome["verdict_id"] and got["verdict_value"]
    assert got["progress"]["total"] >= 1 and got["progress"]["done"] == got["progress"]["total"]
    assert got["started_at"] and got["finished_at"] and got["error_code"] is None
    assert got["next_steps"][0]["tool"] == "forge_wsp_list_rescores"
    assert fake.calls >= 1
    listed = client.get(f"/api/v1/wsp/candidates/{cid}/rescores").json()
    assert listed["count"] == 1 and listed["items"][0]["verdict_id"] == got["verdict_id"]
    assert listed["items"][0]["rescore"]["of_request_sha256"] == sha
    assert [j["job_id"] for j in listed["jobs"]] == [job["job_id"]]
    # The same settings again: the stored verdict, 200, no job, no task, no call.
    calls = fake.calls
    again = client.post(
        f"/api/v1/wsp/candidates/{cid}/rescore", json={"min_gain_pp": 40.0, "B": 300}
    )
    assert again.status_code == 200 and again.json()["verdict_id"] == got["verdict_id"]
    assert len(sent) == 1 and fake.calls == calls
    # A job already run is not run twice.
    assert _execute(ev, job["job_id"], fake)["outcome"] == "skipped" and fake.calls == calls


def test_the_worker_records_each_phase(ev: Ev, sent: list[Any]) -> None:
    from wsp import evaluate

    cid, _ = ev.candidate()
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    seen: list[tuple[str, str, Any, Any]] = []
    real = evaluate.rescore

    def spy(*args: Any, progress: Any = None, **kwargs: Any) -> Any:
        def tell(phase: str, done: Any, total: Any) -> None:
            progress(phase, done, total)
            with ev.world.factory() as session:
                row = rescore_jobs.get(session, job["job_id"])
                seen.append((row.state, row.phase, row.step_done, row.step_total))

        return real(*args, progress=tell, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "rescore", spy)
        _execute(ev, job["job_id"], fake)
    phases = [s[1] for s in seen]
    assert all(s[0] == "running" for s in seen)
    assert phases[0].startswith("rebuilding")
    assert any(p.startswith("scoring") for p in phases)
    assert phases[-1].startswith("deciding the verdict (bootstrap, B = 300)")


def test_a_scorer_refusal_marks_the_job_failed_with_its_code(ev: Ev, sent: list[Any]) -> None:
    cid, _ = ev.candidate()
    fake = scorer(ev, refusal=("scorer_busy", {}))
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    assert _execute(ev, job["job_id"], fake)["outcome"] == "failed"
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "failed" and got["error_code"] == "wsp_scorer_busy"
    assert got["error_message"] and got["finished_at"] and got["verdict_id"] is None
    assert got["next_steps"][0]["tool"] == "forge_wsp_rescore_candidate"
    assert got["next_steps"][0]["args"] == {"candidate_id": cid, "B": 300}
    assert ev.verdicts() == 0
    # A failed job frees the settings: the same settings queue a new job.
    again = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    assert again["job_id"] != job["job_id"] and again["deduplicated"] is False
    assert len(sent) == 2


def test_a_silent_worker_reads_as_interrupted(ev: Ev, sent: list[Any]) -> None:
    cid, _ = ev.candidate()
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    old = dt.datetime.now(dt.UTC) - rescore_jobs.STALE_RUNNING - dt.timedelta(seconds=5)
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE mf_wsp_rescore_jobs SET state = 'running', updated_at = :t"),
            {"t": old},
        )
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "failed" and got["error_code"] == rescore_jobs.INTERRUPTED
    assert client.get(f"/api/v1/wsp/candidates/{cid}/rescores").json()["jobs"][0]["state"] == (
        "failed"
    )


def test_an_unknown_job_is_refused(ev: Ev) -> None:
    client, _ = _client(ev)
    answer = client.get("/api/v1/wsp/rescore-jobs/wsprj_0000000000000000")
    assert answer.status_code == 404, answer.text
    assert answer.json()["error"]["code"] == "wsp_rescore_job_not_found"


def test_the_task_runs_execute_with_the_production_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """The task's wiring: ``miforge.wsp.rescore`` hands its job id to ``rescore_jobs.execute``
    with ``db.session.session_scope``, once."""
    from db import session as db_session

    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        rescore_jobs,
        "execute",
        lambda job_id, factory, **kw: calls.append((job_id, factory)) or {"outcome": "done"},
    )
    assert tasks.rescore_task.run("wsprj_0123456789abcdef") == {"outcome": "done"}
    assert calls == [("wsprj_0123456789abcdef", db_session.session_scope)]


# ------------------------------------------------------- 2026-12-27: card, progress, cancel

CARD = "GPU-0123abcd-0000-1111-2222-333344445555"


def _controls_heard(ev: Ev, job_id: str, fake: Any) -> list[tuple[str, Any, Any]]:
    """Every phase the worker reports, through the real job progress hook."""
    from wsp import evaluate

    seen: list[tuple[str, Any, Any]] = []
    real = evaluate.rescore

    def spy(*args: Any, progress: Any = None, **kwargs: Any) -> Any:
        def tell(phase: str, done: Any, total: Any) -> None:
            seen.append((phase, done, total))
            progress(phase, done, total)

        return real(*args, progress=tell, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "rescore", spy)
        _execute(ev, job_id, fake)
    return seen


def _chunks_of(seen: list[tuple[str, Any, Any]], which: str) -> list[tuple[Any, Any]]:
    return [(d, t) for p, d, t in seen if p.startswith(f"selection-matched controls, {which}")]


def test_the_worker_reports_each_chunk_of_both_streamed_passes(
    ev: Ev, sent: list[Any], card: type[_CardOnCpu]
) -> None:
    """The phase that once ran three hours with nothing reported: two streamed passes, each
    reporting every chunk (done of total) on the job row; the card here holds a few rows."""
    cid, _ = ev.candidate()
    # The intake's practice and parity checks may use the card too; count only this path's.
    card.made.clear()
    card.calls.clear()
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    seen = _controls_heard(ev, job["job_id"], fake)
    for which in ("pass 1 of 2", "pass 2 of 2"):
        chunks = _chunks_of(seen, which)
        total = chunks[0][1]
        assert total > 1 and chunks == [(i, total) for i in range(total + 1)], which
    assert len(card.calls) == 2


class _CardOnCpu:
    """``DevicePractice`` on torch's CPU device standing in for a card; counts its use."""

    made: ClassVar[list[Any]] = []
    calls: ClassVar[list[int]] = []

    def __new__(cls, function: Any, activations: Any, offsets: Any, device: Any) -> Any:
        import torch

        from wsp.practice_device import MeasureDevice

        cls.made.append(device)
        probe = _RealDevicePractice(
            function,
            activations,
            offsets,
            MeasureDevice("cpu-torch"),
            torch_device=torch.device("cpu"),
        )
        widest = int(probe.lengths.max())
        # A "card" that holds about one of the widest rows at a time: every pass streams.
        budget = widest * probe.per_token_bytes(64) + 64 * probe.d_model * 8 + 4096
        inner = _RealDevicePractice(
            function,
            activations,
            offsets,
            MeasureDevice("cpu-torch"),
            torch_device=torch.device("cpu"),
            budget_bytes=budget,
        )
        real = inner.scores

        def scores(heads: Any, **kwargs: Any) -> Any:
            cls.calls.append(len(heads))
            return real(heads, **kwargs)

        inner.scores = scores  # type: ignore[method-assign]
        return inner


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> type[_CardOnCpu]:
    from wsp import practice_device

    _CardOnCpu.made, _CardOnCpu.calls = [], []
    device = practice_device.MeasureDevice("cuda", CARD, "Test card", 0)
    monkeypatch.setattr(practice_device, "select", lambda request: device)
    monkeypatch.setattr(practice_device, "DevicePractice", _CardOnCpu)
    return _CardOnCpu


def _leases(ev: Ev) -> list[tuple[Any, ...]]:
    with ev.world.engine.connect() as conn:
        return [
            tuple(r)
            for r in conn.execute(
                sa.text("SELECT resource, holder_run_id, released_at IS NULL FROM mf_leases")
            ).all()
        ]


def test_a_worker_with_a_card_measures_on_it_under_the_gpu_lease(
    ev: Ev, sent: list[Any], card: type[_CardOnCpu]
) -> None:
    cid, _ = ev.candidate()
    # The intake's practice and parity checks may use the card too; count only this path's.
    card.made.clear()
    card.calls.clear()
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    assert _execute(ev, job["job_id"], fake)["outcome"] == "done"
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["measure_device"] == {"kind": "cuda", "gpu_uuid": CARD, "name": "Test card"}
    # Two streamed passes: the parent, the candidate and both scale probes (K = 1), then both
    # controls at every ladder strength.
    assert len(card.made) == 1 and card.made[0].gpu_uuid == CARD
    assert len(card.calls) == 2 and card.calls[0] == 4 and card.calls[1] % 2 == 0
    # The card was leased to the job and released when it ended.
    assert _leases(ev) == [(CARD, job["job_id"], False)]


def test_a_card_held_by_a_training_run_refuses_gpu_busy(
    ev: Ev, sent: list[Any], card: type[_CardOnCpu]
) -> None:
    cid, _ = ev.candidate()
    # The intake's practice and parity checks may use the card too; count only this path's.
    card.made.clear()
    card.calls.clear()
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    fake = scorer(ev)
    client, _ = _client(ev)
    now = dt.datetime.now(dt.UTC)
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO mf_leases (resource, holder_run_id, acquired_at, expires_at) "
                "VALUES (:r, 'run_training', :a, :e)"
            ),
            {"r": CARD, "a": now, "e": now + dt.timedelta(hours=1)},
        )
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    assert _execute(ev, job["job_id"], fake) == {
        "job_id": job["job_id"],
        "outcome": "failed",
        "error_code": rescore_jobs.GPU_BUSY,
    }
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["error_code"] == "wsp_rescore_gpu_busy" and "run_training" in got["error_message"]
    assert card.made == [] and fake.calls == 0 and ev.verdicts() == 0
    assert got["next_steps"][0]["tool"] == "forge_wsp_rescore_candidate"


def test_a_worker_without_cuda_records_cpu(ev: Ev, sent: list[Any]) -> None:
    from wsp import practice_device

    cid, _ = ev.candidate()
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(practice_device, "cuda_available", lambda: False)
        _execute(ev, job["job_id"], fake)
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "done"
    assert got["measure_device"] == {"kind": "cpu", "gpu_uuid": None, "name": None}
    assert _leases(ev) == []


def test_a_queued_job_is_cancelled_and_never_started(ev: Ev, sent: list[Any]) -> None:
    cid, _ = ev.candidate()
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    answer = client.post(f"/api/v1/wsp/rescore-jobs/{job['job_id']}/cancel")
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["state"] == "failed" and body["error_code"] == rescore_jobs.CANCELLED
    assert _execute(ev, job["job_id"], fake)["outcome"] == "skipped"
    assert fake.calls == 0 and ev.verdicts() == 0
    again = client.post(f"/api/v1/wsp/rescore-jobs/{job['job_id']}/cancel")
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "wsp_rescore_not_cancellable"
    assert client.post("/api/v1/wsp/rescore-jobs/wsprj_0000000000000000/cancel").status_code == 404


def test_a_running_job_stops_at_the_next_chunk_and_stores_nothing(
    ev: Ev, sent: list[Any], card: type[_CardOnCpu]
) -> None:
    from wsp import evaluate

    cid, _ = ev.candidate()
    # The intake's practice and parity checks may use the card too; count only this path's.
    card.made.clear()
    card.calls.clear()
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    seen: list[tuple[str, Any]] = []
    real = evaluate.rescore

    def spy(*args: Any, progress: Any = None, **kwargs: Any) -> Any:
        def tell(phase: str, done: Any, total: Any) -> None:
            seen.append((phase, done))
            progress(phase, done, total)
            if phase.startswith("selection-matched controls, pass 1 of 2") and done == 1:
                client.post(f"/api/v1/wsp/rescore-jobs/{job['job_id']}/cancel")

        return real(*args, progress=tell, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "rescore", spy)
        outcome = _execute(ev, job["job_id"], fake)
    assert outcome["outcome"] == "failed" and outcome["error_code"] == rescore_jobs.CANCELLED
    # Nothing after the chunk that heard the cancel: no second pass, no scorer call.
    assert seen[-1][0].startswith("selection-matched controls, pass 1 of 2") and seen[-1][1] == 1
    assert len(card.calls) == 1
    assert fake.calls == 0 and ev.verdicts() == 0
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "failed" and got["error_code"] == rescore_jobs.CANCELLED
    assert got["error_message"].startswith("Cancelled by the operator; nothing further")


def test_a_cancel_between_scorer_calls_stores_no_verdict(ev: Ev, sent: list[Any]) -> None:
    from wsp import evaluate

    cid, _ = ev.candidate()
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    real = evaluate.rescore

    def spy(*args: Any, progress: Any = None, **kwargs: Any) -> Any:
        def tell(phase: str, done: Any, total: Any) -> None:
            progress(phase, done, total)
            if phase.startswith("scoring"):
                client.post(f"/api/v1/wsp/rescore-jobs/{job['job_id']}/cancel")

        return real(*args, progress=tell, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "rescore", spy)
        outcome = _execute(ev, job["job_id"], fake)
    assert outcome["error_code"] == rescore_jobs.CANCELLED
    assert fake.calls == 0 and ev.verdicts() == 0


def test_a_cancel_that_lands_after_the_last_check_stands(ev: Ev, sent: list[Any]) -> None:
    """The worker finishing must not turn a cancelled job back into done."""
    from wsp import evaluate

    cid, _ = ev.candidate()
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()

    def finished_then_cancelled(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        client.post(f"/api/v1/wsp/rescore-jobs/{job['job_id']}/cancel")
        return {"verdict_id": "wspv_late", "value": "improved"}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "rescore", finished_then_cancelled)
        _execute(ev, job["job_id"], fake)
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "failed" and got["error_code"] == rescore_jobs.CANCELLED
    assert got["verdict_id"] is None


def test_the_heartbeat_renews_the_jobs_card_lease(ev: Ev, sent: list[Any]) -> None:
    import time

    cid, _ = ev.candidate()
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    now = dt.datetime.now(dt.UTC)
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO mf_leases (resource, holder_run_id, acquired_at, expires_at) "
                "VALUES (:r, :h, :a, :e)"
            ),
            {"r": CARD, "h": job["job_id"], "a": now, "e": now + dt.timedelta(seconds=30)},
        )
    with rescore_jobs._heartbeat(ev.world.factory, job["job_id"], 0.05, CARD):
        time.sleep(0.4)
    with ev.world.engine.connect() as conn:
        expires = conn.execute(sa.text("SELECT expires_at FROM mf_leases")).scalar_one()
    expires = expires if isinstance(expires, dt.datetime) else dt.datetime.fromisoformat(expires)
    expires = expires if expires.tzinfo else expires.replace(tzinfo=dt.UTC)
    assert expires - now > dt.timedelta(minutes=10)
