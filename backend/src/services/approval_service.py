# Origin: miDataworks (Onegaishimas/miDataworks) backend/src/services/approval_service.py
# @ a055a38. Mode: adapt (docs/REUSE.md). Kept: the lifecycle, expiry on approve, the digest
# check, `executing` committed before the executor runs, the in-process call of the original
# route function. Changed: sync; the claim is a conditional UPDATE ... WHERE status='pending'
# with its row count checked (atomic on SQLite and PostgreSQL alike, no FOR UPDATE); no
# encrypted secret payload (no gated miForge route accepts a secret, D5); the result stored
# verbatim; refusals through core.errors (012 FTID section 3.2).
"""The approval queue  (F12; FR-012.9, .12 - .14; MR-6 - MR-8).

Lifecycle: ``pending`` -> ``executing`` -> ``executed`` | ``failed``; or ``pending`` ->
``rejected`` | ``expired``.

**Exactly once.** Approving claims the row with ``UPDATE mf_approvals SET status='executing'
WHERE id = :id AND status = 'pending'`` and commits **before** the executor runs. Of two
concurrent approves exactly one sees a row count of 1; the other is refused
``approval_not_pending`` - so the route function is called once, whatever the timing.

**In-process, never an HTTP self-call.** A self-call would have to forge or drop the agent
header and would re-enter the gate. The executor is the original route function, called with
the stored values, a session, and a fresh ``Response``.

**Expiry** is evaluated on read and on approve, so no beat task is needed and an expired row
can never execute.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import sqlalchemy as sa
from fastapi import Response
from fastapi.encoders import jsonable_encoder
from pydantic import TypeAdapter

from core.canonical import sha256_of
from core.config import get_settings
from core.errors import Refusal, refuse
from core.secret_keys import redacted
from models.approval import APPROVAL_STATUSES, Approval
from services.next_step import next_for
from services.result_language import approval_view

log = logging.getLogger(__name__)

HINT = "Waiting for the operator to approve this in miForge's Approvals view."


def now() -> datetime:
    """The current time, aware. Module-level so a test can move the clock."""
    return datetime.now(UTC)


def _aware(moment: datetime) -> datetime:
    """SQLite returns naive datetimes for timezone columns; they were written as UTC."""
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def new_id() -> str:
    """An approval id: ``models.approval.APPROVAL_ID_PATTERN`` (train CL, the contract's)."""
    return f"apr_{uuid.uuid4().hex}"


def create_pending(
    session: Any,
    *,
    action: str,
    executor_key: str,
    payload: dict[str, Any],
    requested_by: str,
    summary: dict[str, Any],
    ttl: timedelta | None = None,
) -> Approval:
    """Store an agent's request. Commits, so the 202 the agent receives names a real row.

    ``ttl`` overrides ``approval_ttl_hours`` (ENH-015: a client connection waits 10 minutes)."""
    stored = jsonable_encoder(payload)
    approval = Approval(
        id=new_id(),
        action=action,
        executor_key=executor_key,
        summary=jsonable_encoder(summary),
        payload=stored,
        request_digest=sha256_of(stored),
        requested_by=requested_by,
        status="pending",
        created_at=now(),
        expires_at=now()
        + (ttl if ttl is not None else timedelta(hours=get_settings().approval_ttl_hours)),
    )
    session.add(approval)
    session.commit()
    log.info(
        "approval requested",
        extra={
            "code": "approval_requested",
            "approval_id": approval.id,
            "action": action,
            "requested_by": requested_by,
        },
    )
    return approval


def pending_body(approval: Approval) -> dict[str, Any]:
    """The ``202`` body an agent receives (FR-012.9).

    The seven legacy keys, then the suite's result language (017 FR-017.3, .4): the
    ``approval`` object and ``next_steps`` naming the one tool to poll. miForge runs the request
    itself once approved (``then: server_runs``), so the caller never calls again.
    """
    body: dict[str, Any] = {
        "approval_id": approval.id,
        "status": approval.status,
        "action": approval.action,
        "summary": redacted(approval.summary),
        "request_digest": "sha256:" + approval.request_digest,
        "expires_at": _aware(approval.expires_at).isoformat(),
        "hint": HINT,
    }
    body["approval"] = approval_view(approval, now())
    body["next_steps"] = [
        next_for(
            "forge_get_approval_status",
            {"approval_id": approval.id},
            "poll until the operator decides in miForge's Approvals view; miForge runs it "
            "once approved, so do not call the tool again",
        )
    ]
    return body


def as_payload(approval: Approval) -> dict[str, Any]:
    """One approval on the wire: the list, one approval, approve, reject and each batch result.

    The stored request is included with every secret-named key's value REDACTED, at any depth
    (``core.secret_keys``; operator 2026-11-26), and so are the stored summary, result and error.
    Filing already refuses keys, so nothing is redacted today; this keeps a key that was ever
    stored from being echoed. The row is unchanged, and ``request_digest`` is the digest of the
    real stored payload, computed at filing: the operator's decision is unaffected."""
    return {
        "approval_id": approval.id,
        "action": approval.action,
        "status": approval.status,
        "summary": redacted(approval.summary),
        "payload": redacted(approval.payload),
        "request_digest": "sha256:" + approval.request_digest,
        "requested_by": approval.requested_by,
        "decided_by": approval.decided_by,
        "reason": approval.reason,
        "batch_id": approval.batch_id,
        "result": redacted(approval.result),
        "error": redacted(approval.error),
        "created_at": _aware(approval.created_at).isoformat(),
        "decided_at": (
            None if approval.decided_at is None else _aware(approval.decided_at).isoformat()
        ),
        "expires_at": _aware(approval.expires_at).isoformat(),
        # The suite's approval object (017 FR-017.3): the stored status, except an unswept
        # pending row past its expiry, which reads expired.
        "approval": approval_view(approval, now()),
    }


def expire_due(session: Any) -> int:
    """Mark every pending approval past its expiry ``expired``. Returns how many."""
    result = session.execute(
        sa.update(Approval)
        .where(Approval.status == "pending", Approval.expires_at <= now())
        .values(status="expired", decided_at=now())
    )
    session.commit()
    return int(getattr(result, "rowcount", 0) or 0)


#: How the query matches ``caller_ref`` (train F-4, CLR-5; it was a Python scan of every row,
#: train CL's debt). Exactly what that scan kept: the payload is an object, and its own
#: ``caller_ref``, or the ``caller_ref`` of one of its object values (a route's JSON body, as the
#: gate stores it), is a JSON **string** equal to the caller's, byte for byte. Never a number, a
#: boolean, an array or an object whose text is the caller's, never a key nested deeper or inside
#: an array, never a prefix, a substring or another case. One form per engine miForge runs on;
#: ``tests/integration/test_approvals_caller_ref.py`` holds both to the former predicate.
CALLER_REF_MATCH = {
    "postgresql": (
        # Debt F4-1 (migration ``0044``): the set of string ``caller_ref``s a payload carries, from
        # an IMMUTABLE function the GIN index ``ix_mf_approvals_caller_refs`` is built on, so the
        # match is an index lookup rather than a read of every row.
        "(mf_approval_caller_refs(mf_approvals.payload) @> ARRAY[CAST(:caller_ref AS text)])"
    ),
    "sqlite": (
        # ``json_each`` walks an array's elements too, hence the object test first.
        "(json_type(mf_approvals.payload) = 'object' AND ("
        "(json_type(mf_approvals.payload, '$.caller_ref') = 'text' "
        "AND json_extract(mf_approvals.payload, '$.caller_ref') = :caller_ref) "
        "OR EXISTS (SELECT 1 FROM json_each(mf_approvals.payload) AS member "
        "WHERE member.type = 'object' AND json_type(member.value, '$.caller_ref') = 'text' "
        "AND json_extract(member.value, '$.caller_ref') = :caller_ref)))"
    ),
}


def caller_ref_match(dialect: str, caller_ref: str) -> sa.TextClause:
    """The ``WHERE`` term that keeps the approvals whose stored request carries ``caller_ref``.
    An engine with no form here is refused rather than matched some other way."""
    if dialect not in CALLER_REF_MATCH:
        raise RuntimeError(f"no caller_ref match for the {dialect!r} engine")
    return sa.text(CALLER_REF_MATCH[dialect]).bindparams(
        sa.bindparam("caller_ref", caller_ref, type_=sa.String)
    )


def listing(
    session: Any,
    status: str | None = None,
    limit: int = 200,
    caller_ref: str | None = None,
    exclude_actions: frozenset[str] = frozenset(),
) -> list[Approval]:
    """Approvals, newest first, after expiring what is due. ``caller_ref`` keeps only those whose
    stored request carries it (debt plan item 5, 2026-11-29), matched in the query since train
    F-4 (:data:`CALLER_REF_MATCH`), so the limit is the query's."""
    if status is not None and status not in APPROVAL_STATUSES:
        raise refuse(
            "invalid_filter",
            f"status must be one of {', '.join(APPROVAL_STATUSES)}.",
            status=status,
        )
    expire_due(session)
    query = sa.select(Approval).order_by(Approval.created_at.desc())
    if status is not None:
        query = query.where(Approval.status == status)
    if caller_ref is not None:
        query = query.where(caller_ref_match(session.get_bind().dialect.name, caller_ref))
    if exclude_actions:
        query = query.where(Approval.action.not_in(sorted(exclude_actions)))
    return list(session.execute(query.limit(limit)).scalars())


def get(session: Any, approval_id: str) -> Approval:
    expire_due(session)
    approval: Approval | None = session.get(Approval, approval_id)
    if approval is None:
        raise refuse("approval_not_found", f"No approval {approval_id!r}.", approval_id=approval_id)
    return approval


def _not_pending(approval: Approval) -> Refusal:
    return refuse(
        "approval_not_pending",
        f"Approval {approval.id} is {approval.status}; only a pending approval can be decided.",
        approval_id=approval.id,
        status=approval.status,
    )


def _claim(session: Any, approval_id: str, to_status: str, **values: Any) -> bool:
    """Move a row from ``pending`` to ``to_status`` iff it is still pending. Commits."""
    result = session.execute(
        sa.update(Approval)
        .where(Approval.id == approval_id, Approval.status == "pending")
        .values(status=to_status, **values)
    )
    session.commit()
    return int(getattr(result, "rowcount", 0) or 0) == 1


def approve(
    session: Any, approval_id: str, decided_by: str = "operator", batch_id: str | None = None
) -> Approval:
    """Run the stored request exactly once and record the outcome (FR-012.12, .14).

    ``batch_id`` is set by :func:`approve_batch` (D79): it is written by the same claim that
    decides the row, so every outcome of a batch - executed, failed, expired - names it.
    """
    from api.agent_origin import EXECUTORS

    stamp: dict[str, Any] = {} if batch_id is None else {"batch_id": batch_id}

    approval = session.get(Approval, approval_id)
    if approval is None:
        raise refuse("approval_not_found", f"No approval {approval_id!r}.", approval_id=approval_id)
    if approval.status == "pending" and _aware(approval.expires_at) <= now():
        _claim(session, approval_id, "expired", decided_at=now(), **stamp)
        session.refresh(approval)
        raise refuse(
            "approval_expired",
            f"Approval {approval_id} expired at {_aware(approval.expires_at).isoformat()} and "
            f"will never run. The agent must ask again.",
            approval_id=approval_id,
        )
    if approval.status != "pending":
        raise _not_pending(approval)
    executor = EXECUTORS.get(approval.executor_key)
    if executor is None:
        raise refuse(
            "approval_executor_missing",
            f"Approval {approval_id} names {approval.executor_key!r}, which this server no "
            f"longer serves. Reject it.",
            approval_id=approval_id,
        )
    if sha256_of(approval.payload) != approval.request_digest:
        envelope = refuse(
            "approval_tampered",
            "The stored request no longer matches the digest taken when it was made; it will "
            "not run.",
            approval_id=approval_id,
        ).envelope()
        _claim(session, approval_id, "failed", error=envelope["error"], decided_at=now(), **stamp)
        raise refuse(
            "approval_tampered",
            "The stored request no longer matches the digest taken when it was made; it will "
            "not run.",
            approval_id=approval_id,
        )

    payload = dict(approval.payload)
    # ---- THE CLAIM. Exactly one caller gets past this line for a given row. --------------
    if not _claim(
        session, approval_id, "executing", decided_by=decided_by, decided_at=now(), **stamp
    ):
        session.refresh(approval)
        raise _not_pending(approval)

    try:
        kwargs: dict[str, Any] = {
            name: TypeAdapter(annotation).validate_python(payload.get(name))
            for name, annotation in executor.value_params.items()
        }
        if executor.session_param is not None:
            kwargs[executor.session_param] = session
        if executor.response_param is not None:
            kwargs[executor.response_param] = Response()
        # AS THE REQUESTER (013 G2): the stored request runs with the agent's identity and this
        # approval's id in force, so what it records names who asked and who approved it.
        from api.agent_origin import Actor, executing_as

        with executing_as(
            Actor(origin="agent", agent=approval.requested_by, approval_id=approval.id)
        ):
            outcome = executor.fn(**kwargs)
        session.commit()
    except Refusal as refusal:
        session.rollback()
        return _finish(session, approval_id, status="failed", error=refusal.envelope()["error"])
    except Exception:
        session.rollback()
        log.exception(
            "an approved request failed",
            extra={"code": "approval_execution_failed", "approval_id": approval_id},
        )
        return _finish(
            session,
            approval_id,
            status="failed",
            error={
                "code": "execution_failed",
                "message": "The approved request failed unexpectedly. Check the server logs "
                "for the correlated entry.",
                "details": {},
            },
        )
    return _finish(session, approval_id, status="executed", result=_result_of(outcome))


#: The actions that change a setting (D79). ``config_write`` covers both writes the settings
#: surface gates: ``PUT /settings/{key}`` (``forge_set_setting``) and ``DELETE /settings/{key}``
#: (``forge_reset_setting``). No other gated route writes a setting.
SETTINGS_CHANGE_ACTIONS: frozenset[str] = frozenset({"config_write"})

#: The most ids one batch may name: the listing's own ceiling, so the operator can never be
#: shown fewer waiting requests than one action approves.
BATCH_MAX = 500


def new_batch_id() -> str:
    return f"bat_{uuid.uuid4().hex}"


def _batch_refusal_reason(approval: Approval | None) -> str | None:
    """Why one id cannot join a batch, or ``None`` when it can."""
    if approval is None:
        return "not_found"
    if approval.action not in SETTINGS_CHANGE_ACTIONS:
        return "not_a_settings_change"
    if approval.status != "pending":
        return f"not_pending ({approval.status})"
    return None


def approve_batch(
    session: Any, approval_ids: list[str], decided_by: str = "operator"
) -> dict[str, Any]:
    """Approve several waiting settings changes with one operator action (ENH-006 D79).

    **Checked before anything runs.** Every id must name a pending ``config_write`` request;
    otherwise the whole batch is refused ``approval_batch_refused`` (409) naming each id and
    why, and no request is approved. Expiry is applied first, so a request past its expiry is
    named ``not_pending (expired)``.

    **Then each through the single-approve path**, :func:`approve`, in the order given: each
    is claimed, executed exactly once and recorded on its own row, decided by the operator,
    with the shared ``batch_id``. A request that fails or is refused while the batch runs
    (another decision got there first, its executor refused) is recorded and the rest still
    run. There is no reject-all.
    """
    if len(approval_ids) == 0 or len(approval_ids) > BATCH_MAX:
        raise refuse(
            "approval_batch_invalid",
            f"Name between 1 and {BATCH_MAX} approval ids.",
            count=len(approval_ids),
        )
    duplicates = sorted({one for one in approval_ids if approval_ids.count(one) > 1})
    if duplicates:
        raise refuse(
            "approval_batch_invalid",
            "Each approval id may appear once in a batch.",
            duplicates=duplicates,
        )
    expire_due(session)
    refused = [
        {"approval_id": one, "reason": reason}
        for one in approval_ids
        if (reason := _batch_refusal_reason(session.get(Approval, one))) is not None
    ]
    if refused:
        named = ", ".join(f"{item['approval_id']} ({item['reason']})" for item in refused)
        raise refuse(
            "approval_batch_refused",
            "Only waiting settings changes can be approved together; nothing was approved. "
            f"Refused: {named}",
            refused=refused,
        )

    batch_id = new_batch_id()
    results: list[dict[str, Any]] = []
    for one in approval_ids:
        refusal_error: dict[str, Any] | None = None
        try:
            approve(session, one, decided_by=decided_by, batch_id=batch_id)
        except Refusal as refusal:
            refusal_error = refusal.envelope()["error"]
        except Exception:
            session.rollback()
            log.exception(
                "a batch approval failed",
                extra={"code": "approval_batch_item_failed", "approval_id": one},
            )
            refusal_error = {
                "code": "execution_failed",
                "message": "The approval failed unexpectedly. Check the server logs for the "
                "correlated entry.",
                "details": {},
            }
        row = session.get(Approval, one)
        session.refresh(row)
        item = as_payload(row)
        if item["error"] is None and refusal_error is not None:
            item["error"] = refusal_error
        item["ok"] = row.status == "executed"
        results.append(item)
    log.info(
        "approval batch decided",
        extra={
            "code": "approval_batch_decided",
            "batch_id": batch_id,
            "count": len(results),
            "executed": sum(1 for item in results if item["ok"]),
        },
    )
    return {"batch_id": batch_id, "count": len(results), "results": results}


def _result_of(outcome: Any) -> Any:
    if isinstance(outcome, Response):
        return {"status_code": outcome.status_code}
    encoded = jsonable_encoder(outcome)
    return {"value": None} if encoded is None else encoded


def _finish(session: Any, approval_id: str, **values: Any) -> Approval:
    session.execute(
        sa.update(Approval)
        .where(Approval.id == approval_id, Approval.status == "executing")
        .values(**values)
    )
    session.commit()
    approval = session.get(Approval, approval_id)
    session.refresh(approval)
    log.info(
        "approval decided",
        extra={"code": "approval_" + str(values.get("status")), "approval_id": approval_id},
    )
    return approval  # type: ignore[no-any-return]


def reject(
    session: Any, approval_id: str, decided_by: str = "operator", reason: str | None = None
) -> Approval:
    """Reject a pending approval. It will never run."""
    approval = get(session, approval_id)
    if approval.status != "pending":
        raise _not_pending(approval)
    if not _claim(
        session, approval_id, "rejected", decided_by=decided_by, decided_at=now(), reason=reason
    ):
        session.refresh(approval)
        raise _not_pending(approval)
    session.refresh(approval)
    return approval
