"""The record of each save of a base model: request, dedupe, outcome (2026-12-25).

Three defects found live on 2026-12-25 meet here:

* **Nothing said how a save ended.** The task wrote no row (the checkpoint index was its only
  record), so a failed save left the UI saying "Queued" forever. Every save now has a
  ``mf_save_base_jobs`` row the worker moves ``queued -> running -> succeeded | failed``, with
  the refusal's code and message, and ``GET /checkpoints/save-base/{job_id}`` and the MCP tool
  ``forge_get_save_base_job`` read it.
* **A retry queued a second save.** :func:`request` inserts the row under a partial unique
  index (one in-flight row per source); a second identical request gets the first job back,
  ``deduplicated: true``, and queues nothing.
* **A saved source was saved again.** A Hub revision whose commit is already in the index as
  ``imported_from`` answers ``already_saved`` with that checkpoint, and queues nothing. A
  directory's bytes can change under the same path, so its digest is checked on the worker,
  before the model is loaded (:func:`services.checkpoints.save_base.peek_source`).
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from core.errors import refuse
from models.save_base_job import IN_FLIGHT, SaveBaseJob

log = logging.getLogger(__name__)

#: An in-flight row older than this is taken as abandoned (its worker died: a rollout kills
#: in-flight work and nothing requeues it), marked failed, and no longer blocks a new save.
#: A save copies about 16 GB for an 8B model; an hour-long copy is far inside this.
ABANDONED_AFTER = timedelta(hours=6)
ABANDONED_CODE = "save_base_abandoned"


def _now() -> datetime:
    return datetime.now(UTC)


def dedupe_key(source_kind: str, source: str, revision: str | None) -> str:
    """One key per source: kind, directory or repository, and the (resolved) revision."""
    text = f"{source_kind}\x00{source}\x00{revision or ''}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def answer(job: SaveBaseJob) -> dict[str, Any]:
    """The job as every route and tool returns it."""
    return {
        "job_id": job.id,
        "status": job.status,
        "source_kind": job.source_kind,
        "source": job.source,
        "revision_requested": job.revision_requested,
        "revision_resolved": job.revision_resolved,
        "task_id": job.task_id,
        "checkpoint": job.checkpoint,
        "run_id": job.run_id,
        "already_saved": job.already_saved,
        "error_code": job.error_code,
        "error_message": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }


def saved_checkpoint_for(
    session: Any, *, source_kind: str, source: str, revision: str | None
) -> Any:
    """The indexed checkpoint already saved from this Hub commit, or ``None``.

    Only a Hub source with a resolved commit: the commit pins the bytes. A directory's bytes can
    change under one path, so a directory is never answered from the index.
    """
    from models.checkpoint import Checkpoint

    if source_kind != "hub" or not revision:
        return None
    rows = session.scalars(select(Checkpoint).where(Checkpoint.imported_from.is_not(None))).all()
    for row in rows:
        imported = row.imported_from or {}
        if (
            imported.get("source_kind") == "hub"
            and imported.get("source") == source
            and imported.get("revision") == revision
        ):
            return row
    return None


def _in_flight(session: Any, key: str) -> SaveBaseJob | None:
    found: SaveBaseJob | None = session.scalars(
        select(SaveBaseJob).where(SaveBaseJob.dedupe_key == key, SaveBaseJob.status.in_(IN_FLIGHT))
    ).first()
    return found


def _expire_abandoned(session: Any, key: str) -> None:
    job = _in_flight(session, key)
    if job is not None and job.updated_at is not None:
        updated = job.updated_at if job.updated_at.tzinfo else job.updated_at.replace(tzinfo=UTC)
        if _now() - updated > ABANDONED_AFTER:
            job.status = "failed"
            job.error_code = ABANDONED_CODE
            job.error_message = (
                f"No word from the worker for over {ABANDONED_AFTER}; it was most likely "
                "restarted with the save in flight. Save again."
            )
            job.updated_at = _now()
            session.commit()


def request(
    session: Any,
    checked: dict[str, Any],
    *,
    path: str | None,
    repo: str | None,
    revision: str | None,
    enqueue: Callable[..., Any],
) -> dict[str, Any]:
    """Queue one save for a pre-flighted source, or answer the one already in flight or done.

    ``checked`` is :func:`services.checkpoints.save_base.preflight`'s answer. Returns the job's
    :func:`answer` plus ``queued``, ``deduplicated`` and ``already_saved``.
    """
    source_kind = str(checked["source_kind"])
    source = str(checked["source"])
    resolved = checked.get("revision_resolved")
    key = dedupe_key(source_kind, source, resolved or checked.get("revision_requested"))

    saved = saved_checkpoint_for(session, source_kind=source_kind, source=source, revision=resolved)
    if saved is not None:
        return {
            "job_id": None,
            "status": "succeeded",
            "queued": False,
            "deduplicated": False,
            "already_saved": True,
            "checkpoint": saved.name,
            "run_id": saved.run_id,
            "source": source,
            "source_kind": source_kind,
            "revision_resolved": resolved,
        }

    _expire_abandoned(session, key)
    now = _now()
    job = SaveBaseJob(
        id=f"sbj_{secrets.token_hex(8)}",
        dedupe_key=key,
        source_kind=source_kind,
        source=source,
        revision_requested=revision,
        revision_resolved=resolved,
        status="queued",
        created_at=now,
        updated_at=now,
    )
    session.add(job)
    try:
        session.commit()
    except IntegrityError:
        # Another request for this source holds the one in-flight slot: answer it.
        session.rollback()
        existing = _in_flight(session, key)
        if existing is None:  # it ended between the insert and this read; say so plainly
            raise refuse(
                "save_base_conflict",
                "A save of this source finished while this request was being filed. Check the "
                "checkpoint list, or save again.",
                source=source,
            ) from None
        log.info(
            "save already in flight",
            extra={"code": "save_base_deduplicated", "job_id": existing.id, "source": source},
        )
        return {**answer(existing), "queued": True, "deduplicated": True, "already_saved": False}

    try:
        task = enqueue(path, repo, revision, checked["hub_access"], job.id)
    except Exception as exc:
        job.status = "failed"
        job.error_code = "save_base_enqueue_failed"
        job.error_message = f"The save could not be queued: {type(exc).__name__}."
        job.updated_at = _now()
        session.commit()
        raise
    job.task_id = getattr(task, "id", None)
    # Built BEFORE the commit: reading the expired row after it would open a new transaction
    # that stays open until the caller closes the session.
    out = {**answer(job), "queued": True, "deduplicated": False, "already_saved": False}
    session.commit()
    return out


def get(session: Any, job_id: str) -> SaveBaseJob:
    job: SaveBaseJob | None = session.get(SaveBaseJob, job_id)
    if job is None:
        raise refuse(
            "save_base_job_not_found",
            f"No save-base job {job_id!r}. List them with GET /checkpoints/save-base.",
            job_id=job_id,
        )
    return job


def recent(session: Any, *, limit: int = 50) -> list[SaveBaseJob]:
    return list(
        session.scalars(
            select(SaveBaseJob).order_by(SaveBaseJob.created_at.desc()).limit(limit)
        ).all()
    )


# ---------------------------------------------------------------- the worker's side


def mark_running(session: Any, job_id: str) -> None:
    job = session.get(SaveBaseJob, job_id)
    if job is not None:
        job.status = "running"
        job.updated_at = _now()


def mark_succeeded(session: Any, job_id: str, result: dict[str, Any]) -> None:
    job = session.get(SaveBaseJob, job_id)
    if job is not None:
        job.status = "succeeded"
        job.checkpoint = str(result.get("checkpoint"))
        job.run_id = result.get("run_id")
        job.already_saved = bool(result.get("already_saved"))
        job.updated_at = _now()


def mark_failed(session: Any, job_id: str, exc: BaseException) -> None:
    job = session.get(SaveBaseJob, job_id)
    if job is not None:
        job.status = "failed"
        job.error_code = str(getattr(exc, "code", None) or type(exc).__name__)[:64]
        job.error_message = str(getattr(exc, "message", None) or exc)[:4000] or type(exc).__name__
        job.updated_at = _now()
