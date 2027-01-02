"""Every evaluation measures its controls on the card under the GPU lease (2026-12-27, operator).

The operator moved the normal evaluate path to the GPU too: ``POST /wsp/candidates/{id}/evaluate``
(the API process) and ``miforge.wsp.evaluate_requested`` (``evaluate.run_requested`` on the
``default`` worker) both reach ``_evaluate_as``, which now selects the card, leases it to
``wspev_<candidate>`` for the call, and hands it to the practice measure. A card held by a training
run refuses ``wsp_measure_gpu_busy`` (409, retryable) with nothing scored or stored. A stored
verdict is answered without touching the card.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from tests.integration.wsp.test_evaluate import Ev, _client, ev, scorer
from tests.integration.wsp.test_rescore_jobs import CARD, _CardOnCpu, _leases, card, sent
from wsp import evaluate
from wsp.models import WspEvaluateRequest
from wsp.settings import get_wsp_settings

__all__ = ["card", "ev", "sent"]


def _settings() -> Any:
    return get_wsp_settings().model_copy(update={"miworkbench_api_url": "http://miworkbench.test"})


def _hold(ev: Ev, holder: str = "run_training") -> None:
    now = dt.datetime.now(dt.UTC)
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO mf_leases (resource, holder_run_id, acquired_at, expires_at) "
                "VALUES (:r, :h, :a, :e)"
            ),
            {"r": CARD, "h": holder, "a": now, "e": now + dt.timedelta(hours=1)},
        )


def test_evaluate_measures_on_the_card_under_the_lease(ev: Ev, card: type[_CardOnCpu]) -> None:
    cid, sha = ev.candidate()
    # The intake's practice and parity checks may use the card too; count only this path's.
    card.made.clear()
    card.calls.clear()
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    fake = scorer(ev)
    with Session(ev.world.engine) as session:
        document = evaluate.evaluate(
            session, cid, sha, settings=_settings(), transport=fake.transport()
        )
        session.commit()
    assert document["value"] and fake.calls >= 1
    assert len(card.made) == 1 and card.made[0].gpu_uuid == CARD
    assert len(card.calls) == 2  # two streamed passes build every control
    assert _leases(ev) == [(CARD, f"wspev_{cid}", False)]
    # A stored verdict is answered without the card.
    card.made.clear()
    with Session(ev.world.engine) as session:
        evaluate.evaluate(session, cid, sha, settings=_settings(), transport=fake.transport())
    assert card.made == [] and len(_leases(ev)) == 1


def test_the_route_refuses_gpu_busy_and_stores_nothing(
    ev: Ev, card: type[_CardOnCpu], monkeypatch: pytest.MonkeyPatch
) -> None:
    cid, sha = ev.candidate()
    # The intake's practice and parity checks may use the card too; count only this path's.
    card.made.clear()
    card.calls.clear()
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    _hold(ev)
    client, _ = _client(ev)
    answer = client.post(f"/api/v1/wsp/candidates/{cid}/evaluate", json={"request_sha256": sha})
    assert answer.status_code == 409, answer.text
    error = answer.json()["error"]
    assert error["code"] == evaluate.MEASURE_GPU_BUSY and "run_training" in error["message"]
    assert card.made == [] and ev.verdicts() == 0


def test_the_requested_sweep_measures_on_the_card_and_retries_busy(
    ev: Ev, card: type[_CardOnCpu]
) -> None:
    cid, sha = ev.candidate()
    # The intake's practice and parity checks may use the card too; count only this path's.
    card.made.clear()
    card.calls.clear()
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    fake = scorer(ev)
    now = dt.datetime.now(dt.UTC)
    with Session(ev.world.engine) as session:
        session.add(WspEvaluateRequest(candidate_id=cid, request_sha256=sha, requested_at=now))
        session.commit()

    def sweep(at: dt.datetime) -> dict[str, str]:
        with Session(ev.world.engine) as session:
            return evaluate.run_requested(
                session, settings=_settings(), transport=fake.transport(), now=at
            )

    _hold(ev)
    # 2026-12-28: busy is transient: the request is kept for a later sweep, not dropped.
    assert sweep(now) == {cid: f"retry:{evaluate.MEASURE_GPU_BUSY}"}
    assert card.made == [] and ev.verdicts() == 0
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))
    later = now + dt.timedelta(seconds=evaluate.REQUEST_RETRY_S)
    assert sweep(later) == {cid: "evaluated"}
    assert len(card.made) == 1 and ev.verdicts() == 1
    assert _leases(ev) == [(CARD, f"wspev_{cid}", False)]
