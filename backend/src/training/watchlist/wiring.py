"""Wiring a pinned watchlist into a run's boundary context  (feature 027, IC-2, IC-3).

:func:`attach` is called once by :func:`training.tasks.drive_run`, after acquisition (the scorer
needs the run's module and tokenizer). It writes the run log's pin record, or the refusal record
**once** (IC-3), and sets ``BoundaryContext.score_watchlist`` only when a watchlist was pinned and
the weights are in this process.

A continued run compares its re-read with the first pin it recorded and refuses
``watchlist_changed_since_start`` on any difference (FR-027.2); that refusal fails the run at
start, before a step, because the operator asked for a watchlist and would otherwise get a curve
whose two halves measure different things.

No ``clients`` import here or anywhere under ``training/`` (AC20): the read happened in
``services.watchlist_run`` and this module receives its result.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training import run_log
from training.watchlist import hook

NOT_RESIDENT = "watchlist_model_not_resident"
NOT_TRAINING = "watchlist_run_not_training"
#: The run statuses whose worker still reaches a boundary that can serve an ad-hoc request.
_TRAINING = frozenset({"pending", "running"})


def request_score(session: Any, run_id: str) -> dict[str, Any]:
    """Record an ad-hoc watchlist score request for ``run_id`` (FR-027.9; review R1 #3).

    The API process never holds a run's weights, so the request is database state the worker's
    boundary consumes (:func:`consume_request`), as F5's save request is. Two requests before one
    boundary collapse into one score; ``request_count`` keeps that two were made.
    """
    import sqlalchemy as sa

    from training.watchlist.tables import WATCHLIST_SCORE_REQUESTS as R

    now = datetime.now(UTC)
    count = session.execute(
        sa.select(R.c.request_count).where(R.c.run_id == run_id)
    ).scalar_one_or_none()
    if count is None:
        session.execute(sa.insert(R).values(run_id=run_id, requested_at=now, request_count=1))
        count = 1
    else:
        count = int(count) + 1
        session.execute(
            sa.update(R).where(R.c.run_id == run_id).values(requested_at=now, request_count=count)
        )
    session.flush()
    return {"run_id": run_id, "requested_at": now.isoformat(), "request_count": count}


def consume_request(session: Any, run_id: str) -> bool:
    """Take ``run_id``'s pending ad-hoc request, if any, and clear it. Read at a boundary."""
    import sqlalchemy as sa

    from training.watchlist.tables import WATCHLIST_SCORE_REQUESTS as R

    taken = session.execute(sa.delete(R).where(R.c.run_id == run_id)).rowcount
    session.flush()
    return bool(taken)


def detach(run_id: str, session: Any) -> None:
    """At run end, success or failure: drop a request no boundary of this run served, so a
    later continue does not score a stale ad-hoc request as if it had just been asked for."""
    if session is None:
        return
    consume_request(session, run_id)


def _latest_record(log_path: Path | None) -> dict[str, Any] | None:
    """The newest pin or refusal record of the run log's watchlist blocks."""
    latest: dict[str, Any] | None = None
    if log_path is None:
        return None
    for record in run_log.read_blocks(log_path, block=hook.BLOCK):
        if record.get("pin") or record.get("refused"):
            latest = record
    return latest


def score_now(session: Any, run: Any, *, log_path: Path | None) -> dict[str, Any] | None:
    """``forge_evaluate_now``'s watchlist answer (FR-027.9): ``None`` when the run has no
    watchlist; otherwise ``pending`` (the request is recorded and the worker scores at its next
    boundary, stored out of cadence) or ``refused`` with the reason by name. Never ``scored``
    here: this runs in the API process, which does not hold the run's weights.
    """
    definition = getattr(run, "definition_resolved", None) or {}
    latest = _latest_record(log_path)
    if latest is None and not definition.get("watchlist"):
        return None
    if latest is not None and latest.get("refused"):
        return _answer("refused", refused=dict(latest["refused"]))
    if getattr(run, "status", None) not in _TRAINING:
        return _answer(
            "refused",
            refused={
                "code": NOT_TRAINING,
                "message": f"The run is {getattr(run, 'status', None)}, so no boundary is left to "
                "score its watchlist out of cadence. Its recorded scores stand.",
            },
        )
    request = request_score(session, str(run.id))
    return _answer("pending", requested_at=request["requested_at"])


def _answer(
    status: str, *, refused: dict[str, Any] | None = None, requested_at: str | None = None
) -> dict[str, Any]:
    return {
        "scored": False,
        "status": status,
        "requested_at": requested_at,
        "refused": refused,
        "scores": [],
    }


@dataclass
class WatchlistSetup:
    """What the run driver hands the loop: the block, the pin or refusal, and the sample prompts.

    ``prompts`` stay in the trainer's memory; nothing here is written anywhere.
    """

    sample: dict[str, Any]
    every: int
    pinned: Any = None
    refused: Any = None
    prompts: list[str] | None = None


def attach(
    boundary_ctx: Any,
    setup: WatchlistSetup | None,
    *,
    module: Any,
    tokenizer: Any,
    record: Any,
    run_id: str,
    log_path: Path | None,
    session: Any,
    start_step: int,
) -> hook.WatchlistScorer | None:
    """Record the pin or the refusal, and set the boundary hook. Returns the scorer, if any."""
    if setup is None:
        return None
    if setup.refused is not None:
        _record(
            log_path,
            hook.refusal_block(run_id, start_step, setup.refused.code, setup.refused.message),
        )
        return None
    pinned = setup.pinned
    if module is None or tokenizer is None:
        # Before the continue check (review R1 #2): a run whose weights are not here scores
        # nothing, so a changed watchlist cannot make its two halves disagree.
        _record(
            log_path,
            hook.refusal_block(
                run_id,
                start_step,
                NOT_RESIDENT,
                "This run's weights are not held in miForge's process (an attached run), so "
                "the watchlist cannot be scored here. The run trains on without watchlist scores.",
            ),
        )
        return None
    first = hook.first_pin(log_path) if start_step > 0 else None
    if first is not None:
        from services.watchlist_source import assert_unchanged

        assert_unchanged(first, pinned)
    scorer = hook.WatchlistScorer(
        pinned,
        module=module,
        tokenizer=tokenizer,
        prompts=setup.prompts or [],
        sample=setup.sample,
        run_id=run_id,
        log_path=log_path,
        session=session,
        # Review R1 #9: a resumed run's freshness is against the FIRST pin's acquisition and step
        # count, so the commits since that load keep counting across the continue.
        base_identity=(first or {}).get("acquired_identity") or hook.identity_of(record, module),
        start_step=int((first or {}).get("acquired_at_step", start_step)),
    )
    record_pin = {
        **pinned.record(),
        "acquired_identity": scorer.base_identity,
        "acquired_at_step": scorer.start_step,
    }
    _record(log_path, hook.pin_block(run_id, start_step, record_pin))
    boundary_ctx.score_watchlist = scorer
    boundary_ctx.watchlist_every = setup.every
    if session is not None:
        boundary_ctx.watchlist_requested = lambda _step: consume_request(session, run_id)
    return scorer


def _record(log_path: Path | None, block: dict[str, Any]) -> None:
    if log_path is not None:
        run_log.append(log_path, block)


__all__ = [
    "NOT_RESIDENT",
    "NOT_TRAINING",
    "WatchlistSetup",
    "attach",
    "consume_request",
    "detach",
    "request_score",
    "score_now",
]
