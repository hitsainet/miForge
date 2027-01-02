"""``miforge.train.save_base_checkpoint``: save a base model as a miForge checkpoint.

The name begins ``miforge.train.`` so ``TASK_ROUTES`` sends it to the ``train`` queue, one job at
a time beside the runs (the merge's arrangement, ADR-006). **It uses no card** (2026-12-25): the
weights are loaded into host memory and re-serialised; ``placement.place`` is never called, so a
card another process fills cannot refuse a save. It writes no ``mf_runs`` row; its
``mf_save_base_jobs`` row says queued, running, succeeded or failed (with the reason), and the
checkpoint's own manifest is the authority for what was written (ADR-004).
"""

from __future__ import annotations

import logging
from typing import Any

from core.logging import configure_logging
from core.runtime_settings import effective_settings
from workers.celery_app import QUEUE_TRAIN, celery_app

log = logging.getLogger(__name__)

TASK_SAVE_BASE = "miforge.train.save_base_checkpoint"


@celery_app.task(name=TASK_SAVE_BASE, queue=QUEUE_TRAIN)  # type: ignore[untyped-decorator]
def save_base_checkpoint(
    path: str | None,
    repo: str | None,
    revision: str | None,
    hub_access: str | None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Load the source into host memory, write ``import-.../step-000000`` atomically, index it.

    ``job_id`` (absent on a message queued before 2026-12-25) is the ``mf_save_base_jobs`` row
    this moves to ``running`` and then ``succeeded`` or ``failed``, each in its own commit, so
    the UI and ``forge_get_save_base_job`` see the outcome whatever the save itself did.
    """
    configure_logging(effective_settings().log_level)
    from db.session import session_scope
    from services import hub_access as hub_access_module
    from services.checkpoints import save_base, save_base_jobs
    from training.tasks import gpu_task_teardown

    if job_id is not None:
        with session_scope() as session:
            save_base_jobs.mark_running(session, job_id)
    # The requester's Hub credential choice (017 FR-017.28): null is the operator's own
    # credential; anything else sends none (fail closed), as a run row's ``hub_access`` does.
    token = None if hub_access is None else False
    try:
        # The teardown still runs: it returns host and allocator memory after a 16 GB load
        # on this long-lived solo worker (2026-12-24), and is a no-op on the card now.
        with (
            gpu_task_teardown("save_base"),
            hub_access_module.run_scope(token),
            session_scope() as session,
        ):
            result = save_base.save(session, path=path, repo=repo, revision=revision)
    except BaseException as exc:
        if job_id is not None:
            with session_scope() as session:
                save_base_jobs.mark_failed(session, job_id, exc)
        raise
    if job_id is not None:
        with session_scope() as session:
            save_base_jobs.mark_succeeded(session, job_id, result)
    return result
