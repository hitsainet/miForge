"""A re-score runs as a queued job, followed to its outcome (2026-12-26).

Found live 2026-12-26 (~3:17 PM ET): ``POST /wsp/candidates/{id}/rescore`` rebuilt every head and
called miWorkbench's scorer INSIDE the API request. The ``api`` container (uvicorn, the process
that serves the UI) ran at ~3000 % CPU for minutes, the MCP call gave up at 60 s, and nothing
anywhere said how far it had got.

Now the route only checks the body (:func:`wsp.evaluate.prepare_rescore`, no head built, no call)
and queues ``miforge.wsp.rescore`` on the ``default`` queue, where the other WSP evaluation task
(``miforge.wsp.evaluate_requested``) runs; the API process does none of the work. It answers
``202`` with this module's job (:func:`answer`), or ``200`` with the stored verdict document when
the same settings were already scored (as before: no job, no call, no count).

* **One job per settings.** A partial unique index allows one ``queued``/``running`` row per
  (candidate, re-score digest); the same settings again answer that job, ``deduplicated: true``,
  and queue nothing.
* **Progress.** The worker writes ``state``, ``phase`` and ``step_done``/``step_total`` (scorer
  calls made of all) as it goes, and a heartbeat every :data:`HEARTBEAT_S` while it runs.
* **On the card (2026-12-27).** The practice measure for the D29 controls runs on a CUDA card
  when the worker sees one (``WSP_MEASURE_GPU``; :mod:`wsp.practice_device`), under the same GPU
  lease a training run takes (``workers.lease``, holder = the job id, renewed by the heartbeat):
  a card held by a run refuses ``wsp_rescore_gpu_busy`` (retryable). ``measure_device`` records
  where it ran. 2026-12-28 (D33): a card that cannot be resolved, or cannot hold the measure
  (``wsp_measure_device_memory_insufficient``, CUDA out of memory), sends the whole re-score to the
  CPU (released card, a fresh start; never mixed devices), and ``measure_device`` records the
  CPU. Progress names each control as it is built (``done`` of ``2K``).
* **Cancel (2026-12-27).** :func:`cancel` marks the job ``failed``/``wsp_rescore_cancelled``; a
  running worker reads that between controls and between scorer calls and stops.
* **A restart is not silence.** A ``running`` row with no heartbeat for :data:`STALE_RUNNING`, or a
  ``queued`` row older than :data:`STALE_QUEUED`, is read as ``failed`` with
  ``wsp_rescore_interrupted`` (a rollout kills in-flight work and nothing requeues it); a new
  request for the same settings then queues afresh.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import logging
import secrets
import threading
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.errors import Refusal, refuse
from services.next_step import next_for
from wsp.models import RESCORE_IN_FLIGHT, WspBundle, WspCandidate, WspRescoreJob, WspRun
from wsp.settings import WSPSettings, get_wsp_settings

log = logging.getLogger(__name__)

HEARTBEAT_S = 30.0
STALE_RUNNING = dt.timedelta(minutes=5)
STALE_QUEUED = dt.timedelta(hours=24)
INTERRUPTED = "wsp_rescore_interrupted"
#: 2026-12-27: the operator cancelled it (``POST /wsp/rescore-jobs/{id}/cancel``); and the card the
#: practice measure runs on was leased to another holder (a training run): retry once it is free.
CANCELLED = "wsp_rescore_cancelled"
GPU_BUSY = "wsp_rescore_gpu_busy"
QUEUED_PHASE = "queued for the worker (miforge.wsp.rescore on the default queue)"

SessionFactory = Callable[[], contextlib.AbstractContextManager[Session]]


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _aware(value: dt.datetime | None) -> dt.datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=dt.UTC)


def _iso(value: dt.datetime | None) -> str | None:
    found = _aware(value)
    return None if found is None else found.isoformat().replace("+00:00", "Z")


def next_steps(job: WspRescoreJob) -> list[dict[str, Any]]:
    """What to call next, by state."""
    if job.state in RESCORE_IN_FLIGHT:
        return [
            next_for(
                "forge_wsp_get_rescore",
                {"job_id": job.job_id},
                "the re-score is queued or running; read it again for its phase and counts "
                "until state is done or failed",
            )
        ]
    if job.state == "done":
        return [
            next_for(
                "forge_wsp_list_rescores",
                {"candidate_id": job.candidate_id},
                f"the re-score's verdict {job.verdict_id} is stored; the list carries its "
                "verdict document",
            )
        ]
    return [
        next_for(
            "forge_wsp_rescore_candidate",
            {"candidate_id": job.candidate_id, **job.body},
            "the re-score failed (error_code says why); once that is fixed, the same settings "
            "queue a new re-score",
        )
    ]


def answer(job: WspRescoreJob) -> dict[str, Any]:
    """The job as every route and tool returns it."""
    progress = (
        None
        if job.step_total is None
        else {"done": int(job.step_done or 0), "total": int(job.step_total)}
    )
    return {
        "job_id": job.job_id,
        "candidate_id": job.candidate_id,
        "state": job.state,
        "phase": job.phase,
        "progress": progress,
        "measure_device": None if job.measure_device is None else dict(job.measure_device),
        "settings": dict(job.settings),
        "request_sha256": job.request_sha256,
        "of_request_sha256": job.of_request_sha256,
        "task_id": job.task_id,
        "verdict_id": job.verdict_id,
        "verdict_value": job.verdict_value,
        "error_code": job.error_code,
        "error_message": job.error_message,
        "created_at": _iso(job.created_at),
        "started_at": _iso(job.started_at),
        "finished_at": _iso(job.finished_at),
        "updated_at": _iso(job.updated_at),
        "next_steps": next_steps(job),
    }


def _fail(job: WspRescoreJob, code: str, message: str, now: dt.datetime) -> None:
    job.state = "failed"
    job.phase = "failed"
    job.error_code = code[:64]
    job.error_message = message[:4000] or code
    job.finished_at = now
    job.updated_at = now


def _expire_stale(session: Session, rows: list[WspRescoreJob]) -> None:
    """Read a row whose worker went quiet as ``failed``/``wsp_rescore_interrupted``."""
    now = _now()
    changed = False
    for job in rows:
        updated = _aware(job.updated_at) or now
        if job.state == "running" and now - updated > STALE_RUNNING:
            _fail(
                job,
                INTERRUPTED,
                f"No heartbeat from the worker for over {STALE_RUNNING}; it was most likely "
                "restarted with the re-score in flight. Re-score again with the same settings.",
                now,
            )
            changed = True
        elif job.state == "queued" and now - (_aware(job.created_at) or now) > STALE_QUEUED:
            _fail(
                job,
                INTERRUPTED,
                f"Queued for over {STALE_QUEUED} and never started; the queued message was most "
                "likely lost. Re-score again with the same settings.",
                now,
            )
            changed = True
    if changed:
        session.commit()


def _in_flight(session: Session, candidate_id: str, digest: str) -> WspRescoreJob | None:
    rows = list(
        session.scalars(
            sa.select(WspRescoreJob).where(
                WspRescoreJob.candidate_id == candidate_id,
                WspRescoreJob.request_sha256 == digest,
                WspRescoreJob.state.in_(RESCORE_IN_FLIGHT),
            )
        ).all()
    )
    _expire_stale(session, rows)
    return next((r for r in rows if r.state in RESCORE_IN_FLIGHT), None)


def request(
    session: Session,
    candidate_id: str,
    body: Any,
    *,
    enqueue: Callable[[str], Any],
    settings: WSPSettings | None = None,
) -> tuple[int, dict[str, Any]]:
    """Check one re-score and queue it, or answer the one already stored or in flight.

    Answers ``(200, verdict document)`` when these settings were already scored (no job, no
    call), else ``(202, job)`` with ``queued`` and ``deduplicated``. ``enqueue(job_id)`` sends the
    task; it is called at most once, and never for a refusal or a duplicate.
    """
    from wsp import evaluate

    settings = settings or get_wsp_settings()
    prepared = evaluate.prepare_rescore(session, candidate_id, body, settings=settings)
    stored = evaluate.stored_verdict(session, candidate_id, prepared.digest)
    if stored is not None and evaluate.answered(stored):
        return 200, dict(stored.document)
    existing = _in_flight(session, candidate_id, prepared.digest)
    if existing is not None:
        return 202, {**answer(existing), "queued": True, "deduplicated": True}
    if prepared.bundle_kind == "barrier_probe":
        # D50c (operator, 2026-12-28; review 034-B): a NEW barrier re-score is refused while
        # ``wsp_barrier_enabled`` is off, with the start path's refusal (``wsp_phase_not_enabled``).
        # A re-score already stored or in flight is answered above, as a started run keeps going.
        from wsp import freeze

        freeze.check_kind_open({"bundle_kind": prepared.bundle_kind}, settings)
    now = _now()
    job = WspRescoreJob(
        job_id=f"wsprj_{secrets.token_hex(8)}",
        candidate_id=candidate_id,
        request_sha256=prepared.digest,
        of_request_sha256=prepared.of_request_sha256,
        body=dict(body),
        settings=dict(prepared.changed),
        state="queued",
        phase=QUEUED_PHASE,
        created_at=now,
        updated_at=now,
    )
    session.add(job)
    try:
        session.commit()  # the worker must see the row
    except IntegrityError:
        session.rollback()
        existing = _in_flight(session, candidate_id, prepared.digest)
        if existing is None:
            raise refuse(
                "wsp_rescore_conflict",
                "A re-score with these settings finished while this request was being filed. "
                "List the candidate's re-scores, or re-score again.",
                candidate_id=candidate_id,
            ) from None
        return 202, {**answer(existing), "queued": True, "deduplicated": True}
    try:
        task = enqueue(job.job_id)
    except Exception as exc:
        _fail(
            job,
            "wsp_rescore_enqueue_failed",
            f"The re-score could not be queued: {type(exc).__name__}.",
            _now(),
        )
        session.commit()
        raise
    job.task_id = getattr(task, "id", None)
    out = {**answer(job), "queued": True, "deduplicated": False}
    session.commit()
    return 202, out


def get(session: Session, job_id: str) -> WspRescoreJob:
    job = session.get(WspRescoreJob, job_id)
    if job is None:
        raise refuse(
            "wsp_rescore_job_not_found",
            f"No re-score job {job_id!r}. List a candidate's with GET "
            "/wsp/candidates/{candidate_id}/rescores.",
            job_id=job_id,
        )
    _expire_stale(session, [job])
    return job


def cancel(session: Session, job_id: str) -> WspRescoreJob:
    """Cancel a queued or running re-score (2026-12-27). It reads ``failed`` with
    ``wsp_rescore_cancelled`` at once; a queued job is never started, and a running worker stops at
    its next control or scorer call (cooperative: a solo worker reads no control queue). Refuses
    ``wsp_rescore_not_cancellable`` (409) for a job that already ended."""
    job = get(session, job_id)
    if job.state not in RESCORE_IN_FLIGHT:
        raise refuse(
            "wsp_rescore_not_cancellable",
            f"Re-score job {job_id} already ended ({job.state}); only a queued or running one "
            "can be cancelled.",
            job_id=job_id,
            state=job.state,
        )
    _fail(job, CANCELLED, "Cancelled by the operator; nothing further is scored or stored.", _now())
    session.commit()
    return job


def for_candidate(session: Session, candidate_id: str, *, limit: int = 50) -> list[WspRescoreJob]:
    rows = list(
        session.scalars(
            sa.select(WspRescoreJob)
            .where(WspRescoreJob.candidate_id == candidate_id)
            .order_by(WspRescoreJob.created_at.desc(), WspRescoreJob.job_id.desc())
            .limit(limit)
        ).all()
    )
    _expire_stale(session, rows)
    return rows


# ---------------------------------------------------------------- the worker's side


def _update(factory: SessionFactory, job_id: str, **values: Any) -> None:
    with factory() as session:
        job = session.get(WspRescoreJob, job_id)
        if job is None:
            return
        for key, value in values.items():
            setattr(job, key, value)
        job.updated_at = _now()
        session.commit()


@contextlib.contextmanager
def _heartbeat(
    factory: SessionFactory, job_id: str, every_s: float, gpu_uuid: str | None = None
) -> Iterator[None]:
    """Bump ``updated_at`` every ``every_s`` while the work runs (a long bootstrap or scorer call
    writes no progress), so only a dead worker's row goes stale; and renew the card's lease when
    the job holds one, so it lapses only with a dead worker."""
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(every_s):
            try:
                _update(factory, job_id)
                if gpu_uuid is not None:
                    from workers import lease

                    with factory() as session:
                        lease.renew(session, job_id, gpu_uuid)
                        session.commit()
            except Exception:  # a missed beat is not a failed re-score
                log.warning("wsp rescore heartbeat failed", exc_info=True)

    thread = threading.Thread(target=beat, name=f"rescore-{job_id}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def execute(
    job_id: str,
    factory: SessionFactory,
    *,
    settings: WSPSettings | None = None,
    transport: httpx.BaseTransport | None = None,
    heartbeat_s: float = HEARTBEAT_S,
) -> dict[str, Any]:
    """Run one queued re-score: ``queued -> running -> done | failed``, each in its own commit.

    A job that is no longer ``queued`` (already run, or read as interrupted) is left alone.
    """
    from wsp import evaluate

    settings = settings or get_wsp_settings()
    with factory() as session:
        job = session.get(WspRescoreJob, job_id)
        if job is None or job.state != "queued":
            return {"job_id": job_id, "outcome": "skipped", "state": getattr(job, "state", None)}
        candidate_id, body = job.candidate_id, dict(job.body)
        now = _now()
        job.state, job.started_at, job.updated_at = "running", now, now
        job.phase = "starting"
        session.commit()

    def progress(phase: str, done: int | None, total: int | None) -> None:
        try:
            _update(factory, job_id, phase=phase, step_done=done, step_total=total)
        except Exception:  # progress is a report, never the work
            log.warning("wsp rescore progress not recorded", exc_info=True)

    def cancelled() -> None:
        if _was_cancelled(factory, job_id):
            raise refuse(CANCELLED, "Cancelled by the operator.", job_id=job_id)

    def measured_on(device: Any) -> dict[str, Any]:
        gpu = device.gpu_uuid if device.kind == "cuda" else None
        with _heartbeat(factory, job_id, heartbeat_s, gpu), factory() as session:
            document = evaluate.rescore(
                session,
                candidate_id,
                body,
                settings=settings,
                transport=transport,
                progress=progress,
                device=device,
                cancelled=cancelled,
            )
            session.commit()
        return document

    device: Any = None
    try:
        device = _take_device(factory, job_id, settings)
        try:
            document = measured_on(device)
        except evaluate.CardCannotHoldError as fell:
            # 2026-12-28 (D33): the card could not hold the measure; nothing was scored. The card
            # is released and the WHOLE re-score runs again on the CPU, recorded on the job.
            with factory() as session:
                evaluate.refuse_days_on_cpu(_bundle_of(session, candidate_id), fell, GPU_BUSY)
            # Its frames (and its cause's) hold the card measure.
            fell.__cause__ = fell.__context__ = fell.__traceback__ = None
            _release_device(factory, job_id, device)
            device = _on_cpu_instead(factory, job_id, fell)
            document = measured_on(device)
    except Refusal as refusal:
        _finish_failed(factory, job_id, refusal.code, refusal.message)
        return {"job_id": job_id, "outcome": "failed", "error_code": refusal.code}
    except Exception as exc:
        _finish_failed(factory, job_id, "wsp_rescore_failed", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _release_device(factory, job_id, device)
    with factory() as session:
        job = session.get(WspRescoreJob, job_id)
        if job is not None and job.state == "running":  # a cancel that landed last stands
            now = _now()
            job.state, job.phase, job.finished_at, job.updated_at = "done", "done", now, now
            job.verdict_id = document.get("verdict_id")
            job.verdict_value = document.get("value")
            session.commit()
    return {"job_id": job_id, "outcome": "done", "verdict_id": document.get("verdict_id")}


def _bundle_of(session: Session, candidate_id: str) -> WspBundle | None:
    """The bundle the candidate's run edited."""
    return session.scalar(
        sa.select(WspBundle)
        .join(WspRun, WspRun.bundle_sha256 == WspBundle.bundle_sha256)
        .join(WspCandidate, WspCandidate.run_id == WspRun.run_id)
        .where(WspCandidate.candidate_id == candidate_id)
    )


def _was_cancelled(factory: SessionFactory, job_id: str) -> bool:
    with factory() as session:
        job = session.get(WspRescoreJob, job_id)
        return job is None or job.error_code == CANCELLED


def _take_device(factory: SessionFactory, job_id: str, settings: WSPSettings) -> Any:
    """The practice measure's device, recorded on the job; a card is leased first (one holder per
    card, as a training run holds it), or the job refuses ``wsp_rescore_gpu_busy``."""
    from core.gpu import Device
    from workers import lease
    from wsp import practice_device

    # 2026-12-28 (D33): no card to resolve is the CPU, not a failed re-score.
    device = practice_device.select_or_cpu(settings.wsp_measure_gpu, job_id)
    if device.kind == "cuda":
        with factory() as session:
            try:
                lease.acquire(
                    session,
                    job_id,
                    device=Device(
                        str(device.gpu_uuid), str(device.name), int(device.torch_index or 0)
                    ),
                )
            except Refusal as refusal:
                if refusal.code != "gpu_lease_held":
                    raise
                raise refuse(
                    GPU_BUSY,
                    f"{refusal.message} The re-score scores its controls on that card, so it waits "
                    "for no one: re-score again with the same settings once the card is free.",
                    gpu_uuid=device.gpu_uuid,
                ) from refusal
            session.commit()
    where = "cpu (numpy)" if device.kind == "cpu" else f"{device.name} {device.gpu_uuid}"
    _update(
        factory,
        job_id,
        measure_device=device.record(),
        phase=f"measuring on {where}",
    )
    return device


def _on_cpu_instead(factory: SessionFactory, job_id: str, fell: Any) -> Any:
    """2026-12-28 (D33): the job's measure moves to the CPU after the card could not hold it;
    ``measure_device`` records the CPU (the device that actually measured) and the phase says
    which card refused and why."""
    from wsp.practice_device import CPU

    log.info("wsp rescore measure fell back to cpu", extra=fell.log_extra(job_id))
    _update(
        factory,
        job_id,
        measure_device=CPU.record(),
        phase=(
            f"measuring on cpu (numpy): {fell.device.name} {fell.device.gpu_uuid} could not hold "
            f"the measure ({fell.code})"
        ),
    )
    return CPU


def _release_device(factory: SessionFactory, job_id: str, device: Any) -> None:
    if device is None or device.kind != "cuda":
        return
    from workers import lease
    from wsp.practice_device import release_card_memory

    # 2026-12-28: the card's cached memory goes back to the driver before the lease does.
    release_card_memory(device, job_id)

    try:
        with factory() as session:
            lease.release(session, job_id, str(device.gpu_uuid))
            session.commit()
    except Exception:  # the lease's expiry frees the card if this fails
        log.warning("wsp rescore lease release failed", exc_info=True)


def _finish_failed(factory: SessionFactory, job_id: str, code: str, message: str) -> None:
    with factory() as session:
        job = session.get(WspRescoreJob, job_id)
        if job is not None and job.error_code != CANCELLED:
            _fail(job, code, message, _now())
            session.commit()
