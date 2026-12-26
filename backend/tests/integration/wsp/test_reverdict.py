"""Re-verdicts (016 FTASKS 30.8; operator 2026-12-20): a stored verdict concluded again under
today's rules, from its stored readings only.

- ``verdict.reconclude`` on a verdict ``judge`` just wrote gives the SAME value (one rule set:
  default, a request's ``min_gain_pp``, the twin gate on): the agreement that makes a moved value
  mean the rules moved;
- the routes are in the LIVE app: a preview stores nothing; a record appends a row naming the
  verdict and the record it supersedes and never changes ``mf_wsp_verdicts``;
- an agent's record is gated (``wsp_reverdict``) only when the value would move.
"""

# ruff: noqa: F811 - ``ev`` is test_evaluate's fixture, imported and used by name
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import sqlalchemy as sa

from tests.integration.wsp.test_evaluate import Ev, _client, ev, scorer  # noqa: F401
from tests.integration.wsp.test_evaluate_d34 import _judge
from wsp import verdict

AGENT = {"X-Miforge-Agent": "agent:reverdict-test"}


@pytest.mark.parametrize(
    ("request_over", "settings"),
    [
        ({}, {}),
        ({"min_gain_pp": 50.0}, {}),
        ({}, {"wsp_twin_gates": True, "shift": 100.0}),
    ],
    ids=["default", "min_gain", "twin_gate"],
)
def test_a_fresh_verdict_reconcludes_to_its_own_value(
    ev: Ev, request_over: dict[str, Any], settings: dict[str, Any]
) -> None:
    from wsp.models import WspRun

    shift = float(settings.pop("shift", 0.0))
    document = _judge(ev, request=request_over or None, shift=shift, **settings)
    with ev.world.factory() as session:
        run = session.scalars(sa.select(WspRun)).first()
        assert run is not None
        request = {**run.request, **request_over}
    out = verdict.reconclude(
        document,
        request,
        tau_ret_pp=2.0,
        twin_gates=bool(settings.get("wsp_twin_gates", False)),
    )
    assert out.value == document["value"]
    assert out.reasons == document["reasons"]
    assert out.mixed_guards == document["mixed_guards"]


def test_a_guard_reading_concludes_mixed_where_a_pre_a2_verdict_stored_not_significant(
    ev: Ev,
) -> None:
    """The record-what-moved case of 30.8: a recut-bar guard blocked ``improved``, a verdict
    stored before D33 said ``not_significant``; today's rules say ``mixed``."""
    document = _judge(ev)
    eval_set = next(s for s in document["per_set"] if s["primary"])
    for d in eval_set["deltas"]:
        if d["against"] == "baseline:threshold_recut" and d["metric"] == "recall_at_bar":
            d.update(lower=-0.3, upper=-0.1, estimate=-0.2)
    document["value"] = "not_significant"
    out = verdict.reconclude(document, {"guards": None})
    assert out.value == "mixed"
    assert out.mixed_guards == ["recall_at_bar:eval"]


@contextmanager
def _routes(ev: Ev, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The live app, with the gate predicate's own session on the test database."""
    from tests.support.jobs import session_for

    monkeypatch.setattr("db.session.session_scope", lambda: session_for(ev.world.engine))
    client, _app = _client(ev)
    yield client


def _evaluated(ev: Ev) -> tuple[str, str]:
    cid, sha = ev.candidate()
    stored = ev.evaluate(cid, sha, scorer(ev))
    with ev.world.engine.connect() as conn:
        run_id = conn.execute(
            sa.text("SELECT run_id FROM mf_wsp_candidates WHERE candidate_id = :c"), {"c": cid}
        ).scalar_one()
    return str(run_id), str(stored["verdict_id"])


def _rows(ev: Ev, table: str) -> list[dict[str, Any]]:
    with ev.world.engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(sa.text(f"SELECT * FROM {table}"))]


def test_the_routes_are_in_the_live_app() -> None:
    from api.app import create_app
    from api.route_table import mounted_api_routes

    served = {(m, r.path) for r in mounted_api_routes(create_app()) for m in r.methods or ()}
    for key in [
        ("GET", "/api/v1/wsp/runs/{run_id}/reverdict"),
        ("GET", "/api/v1/wsp/runs/{run_id}/reverdicts"),
        ("POST", "/api/v1/wsp/runs/{run_id}/reverdicts"),
    ]:
        assert key in served, key


def test_preview_stores_nothing_and_each_record_names_what_it_supersedes(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, verdict_id = _evaluated(ev)
    before = _rows(ev, "mf_wsp_verdicts")
    with _routes(ev, monkeypatch) as client:
        preview = client.get(f"/api/v1/wsp/runs/{run_id}/reverdict")
        assert preview.status_code == 200, preview.text
        body = preview.json()
        assert body["recorded"] is False and body["reverdict_id"] is None
        assert (body["verdict_id"], body["supersedes"]) == (verdict_id, verdict_id)
        assert body["value"] == body["previous_value"] == "improved" and body["moved"] is False
        rules = {g["rule"] for g in body["not_reevaluated"]}
        assert "grouped_resample" in rules
        assert _rows(ev, "mf_wsp_reverdicts") == []

        first = client.post(f"/api/v1/wsp/runs/{run_id}/reverdicts")
        assert first.status_code == 201, first.text
        second = client.post(f"/api/v1/wsp/runs/{run_id}/reverdicts", headers=AGENT)
        assert second.status_code == 201, second.text  # unchanged value: an agent records at once
        listed = client.get(f"/api/v1/wsp/runs/{run_id}/reverdicts").json()
    one, two = first.json(), second.json()
    assert one["recorded"] is True and one["supersedes"] == verdict_id
    assert one["requested_by"] == "operator"
    assert two["supersedes"] == one["reverdict_id"]
    assert two["requested_by"] == "agent:reverdict-test"
    assert listed["count"] == 2
    assert [i["reverdict_id"] for i in listed["items"]] == [
        two["reverdict_id"],
        one["reverdict_id"],
    ]
    assert _rows(ev, "mf_wsp_verdicts") == before  # the stored verdict never changes


def test_an_agents_record_that_moves_the_value_waits_for_the_operator(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, verdict_id = _evaluated(ev)
    with ev.world.engine.begin() as conn:
        # A recorded re-verdict that read differently: today's value moves away from it.
        conn.execute(
            sa.text(
                "INSERT INTO mf_wsp_reverdicts (reverdict_id, verdict_id, supersedes, run_id, "
                "value, previous_value, document, requested_by, created_at) VALUES "
                "('wspr_000000000000', :v, :v, :r, 'not_significant', 'improved', '{}', "
                "'operator', '2026-12-01 00:00:00+00:00')"
            ),
            {"v": verdict_id, "r": run_id},
        )
    with _routes(ev, monkeypatch) as client:
        preview = client.get(f"/api/v1/wsp/runs/{run_id}/reverdict").json()
        assert preview["moved"] is True and preview["previous_value"] == "not_significant"
        pending = client.post(f"/api/v1/wsp/runs/{run_id}/reverdicts", headers=AGENT)
    assert pending.status_code == 202, pending.text
    assert pending.json()["action"] == "wsp_reverdict"
    approvals = _rows(ev, "mf_approvals")
    assert [a["action"] for a in approvals] == ["wsp_reverdict"]
    assert len(_rows(ev, "mf_wsp_reverdicts")) == 1  # nothing recorded until approved


def test_a_run_without_a_verdict_is_refused(ev: Ev, monkeypatch: pytest.MonkeyPatch) -> None:
    ev.candidate()
    with ev.world.engine.connect() as conn:
        run_id = conn.execute(sa.text("SELECT run_id FROM mf_wsp_runs")).scalar_one()
    with _routes(ev, monkeypatch) as client:
        got = client.get(f"/api/v1/wsp/runs/{run_id}/reverdict")
    assert got.status_code == 409
    assert got.json()["error"]["code"] == "wsp_reverdict_no_verdict"
