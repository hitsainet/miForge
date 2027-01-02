"""A hand-written program for a verdict, and control re-scoring (2026-12-26).

**Submission** (``POST /wsp/submissions``, ``wsp.runs.prepare_submission``/``create_submission``):
end to end through the REAL driver, supervisor and worker child (``test_replay_and_rerun``'s world),
a submitted program builds the same edit an editor-written program run built, with no endpoint,
gateway or token, and the run's frozen request names its author. Through the real app, the
operator's call runs at once and an agent's call files a ``wsp_session`` approval and queues
nothing.

**Re-score** (``POST /wsp/candidates/{id}/rescore``, ``wsp.evaluate.rescore``): ``test_evaluate``'s
world (the real driver, intake and ``store``; the fake scorer validating every request and answer
against the vendored contract). A re-score is a NEW verdict under its own digest; the run's verdict
is never replaced, the same settings again make no call, and the settings it changed reach the
decision. **Groups** (D31): a set whose answer declares a prompt group carries its breakdown.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from core.errors import Refusal
from tests.integration.wsp.test_dispatch import World
from tests.integration.wsp.test_dispatch import world as world
from tests.integration.wsp.test_evaluate import Ev, _client, _validate_verdict, ev, scorer
from tests.integration.wsp.test_replay_and_rerun import (
    PROGRAM,
    FakeGateway,
    _document,
    _session,
    gateway,
    real_worker,
)
from wsp import evaluate, reproduce, rescore_jobs, runs, tasks
from wsp.settings import get_wsp_settings

__all__ = ["ev", "gateway", "real_worker", "world"]

AGENT = {"X-Miforge-Agent": "agent:forge-mcp"}


def _runs(world: World) -> int:
    with world.engine.connect() as conn:
        return int(conn.execute(sa.text("SELECT COUNT(*) FROM mf_wsp_runs")).scalar_one())


def _submit(world: World, like: str, source: str, caller: str = "operator") -> str:
    with world.factory() as s:
        prepared = runs.prepare_submission(
            s,
            {"like_run_id": like, "program": source, "support_set": {"kind": "practice_train"}},
            caller,
            "person" if caller == "operator" else "agent",
            world.settings,
        )
        row = runs.create_submission(s, prepared, world.settings)
        s.commit()
        return row.run_id


# =============================================================================== submission


class TestSubmission:
    def test_a_submitted_program_is_built_like_the_editors_and_names_its_author(
        self, world: World, tmp_path: Path, real_worker: Any, gateway: FakeGateway
    ) -> None:
        session_id, _ = _session(world, tmp_path, mode="program", source=PROGRAM)
        submitted = _submit(world, session_id, PROGRAM)
        real_worker.run()
        row, editor = world.run(submitted), world.run(session_id)
        assert row["status"] == "completed", row["failure"]
        assert row["outcome"] == "candidate"
        # The same program, the same sandbox: the same edit as the editor's run built.
        assert row["content_sha256"] == editor["content_sha256"]
        assert row["gateway_token_sha256"] is None and row["endpoint_id"] is None
        assert gateway.connections == 0
        doc = _document(world, submitted)
        assert doc["request"]["author"] == {"kind": "person", "name": "operator"}
        assert doc["request"]["mode"] == "program_rerun"
        assert doc["request"]["kind"] == _document(world, session_id)["request"]["kind"]
        assert "author" not in _document(world, session_id)["request"]
        # Its candidate is its own reproduction (the worker ran it twice and compared).
        with world.factory() as s:
            from wsp.models import WspCandidate

            cand = s.scalar(sa.select(WspCandidate).where(WspCandidate.run_id == submitted))
            assert cand is not None
            found = reproduce.state(
                s,
                world.settings.model_copy(update={"wsp_evaluate_requires_reproduction": True}),
                cand,
            )
            assert (found.state, found.replay_run_id) == ("reproduced", submitted)

    def test_an_agents_submission_names_the_agent(self, world: World, tmp_path: Path) -> None:
        session_id, _ = _session(world, tmp_path, mode="program", source=PROGRAM)
        run_id = _submit(world, session_id, PROGRAM + "\n# mine\n", caller="agent:forge-mcp")
        doc = _document(world, run_id)
        assert doc["request"]["author"] == {"kind": "agent", "name": "agent:forge-mcp"}
        assert world.run(run_id)["caller"] == "agent:forge-mcp"
        with world.engine.connect() as conn:
            first = conn.execute(
                sa.text("SELECT first_run_id FROM mf_wsp_programs WHERE program_sha256 = :s"),
                {"s": doc["program_sha256"]},
            ).scalar_one()
        assert first == run_id
        assert (
            runs.program_path(world.settings, doc["program_sha256"])
            .read_text()
            .endswith("# mine\n")
        )

    @pytest.mark.parametrize(
        ("body", "code"),
        [
            ({"like_run_id": "LIKE", "program": "  "}, "validation_failed"),
            ({"like_run_id": "LIKE"}, "validation_failed"),
            ({"like_run_id": "LIKE", "program": "x=1", "endpoint_id": "e"}, "validation_failed"),
            (
                {"like_run_id": "LIKE", "program": "x=1", "support_set": {"kind": "heldout"}},
                "validation_failed",
            ),
            ({"like_run_id": "wsp_000000000000", "program": "x=1"}, "wsp_run_not_found"),
        ],
    )
    def test_a_bad_submission_is_refused_and_stores_nothing(
        self, world: World, tmp_path: Path, body: dict[str, Any], code: str
    ) -> None:
        session_id, _ = _session(world, tmp_path, mode="program", source=PROGRAM)
        body = {k: (session_id if v == "LIKE" else v) for k, v in body.items()}
        before = _runs(world)
        with world.factory() as s, pytest.raises(Refusal) as caught:
            runs.prepare_submission(s, body, "operator", "person", world.settings)
        assert caught.value.code == code
        assert _runs(world) == before

    def test_a_replay_is_not_a_template(self, world: World, tmp_path: Path) -> None:
        session_id, _ = _session(world, tmp_path, mode="program", source=PROGRAM)
        with world.factory() as s:
            replay = runs.create_replay(s, session_id, "operator", world.settings).run_id
            s.commit()
        with world.factory() as s, pytest.raises(Refusal) as caught:
            runs.prepare_submission(
                s, {"like_run_id": replay, "program": PROGRAM}, "operator", "person"
            )
        assert caught.value.code == "validation_failed"


class TestSubmissionRoute:
    """Through ``create_app``: the route, the gate decorator and the approval service."""

    def test_the_operators_call_queues_the_run_at_once(self, ev: Ev) -> None:
        cid, _ = ev.candidate()
        like = _run_of(ev, cid)
        client, _ = _client(ev)
        answer = client.post(
            "/api/v1/wsp/submissions", json={"like_run_id": like, "program": PROGRAM}
        )
        assert answer.status_code == 201, answer.text
        body = answer.json()
        assert body["author"] == {"kind": "person", "name": "operator"}
        assert body["status"] == "queued"
        row = ev.world.run(body["run_id"])
        assert row["program_sha256"] == body["program_sha256"]
        got = client.get(f"/api/v1/wsp/runs/{body['run_id']}").json()
        assert got["request"]["author"] == {"kind": "person", "name": "operator"}

    def test_an_agents_call_waits_for_the_operator_as_wsp_session(self, ev: Ev) -> None:
        cid, _ = ev.candidate()
        like = _run_of(ev, cid)
        client, _ = _client(ev)
        before = _count(ev, "mf_wsp_runs")
        answer = client.post(
            "/api/v1/wsp/submissions",
            json={"like_run_id": like, "program": PROGRAM},
            headers=AGENT,
        )
        assert answer.status_code == 202, answer.text
        pending = answer.json()
        assert pending["status"] == "pending"
        assert _count(ev, "mf_wsp_runs") == before  # nothing queued before the operator decides
        with ev.world.engine.connect() as conn:
            rows = conn.execute(sa.text("SELECT action, summary FROM mf_approvals")).all()
        assert len(rows) == 1 and rows[0][0] == "wsp_session"
        summary = rows[0][1]
        summary = summary if isinstance(summary, dict) else __import__("json").loads(summary)
        assert summary["author"] == {"kind": "agent", "name": "agent:forge-mcp"}
        assert summary["like_run_id"] == like and summary["mode"] == "submitted_program"


def _run_of(ev: Ev, cid: str) -> str:
    with ev.world.engine.connect() as conn:
        return str(
            conn.execute(
                sa.text("SELECT run_id FROM mf_wsp_candidates WHERE candidate_id = :c"),
                {"c": cid},
            ).scalar_one()
        )


def _count(ev: Ev, table: str) -> int:
    with ev.world.engine.connect() as conn:
        return int(conn.execute(sa.text(f"SELECT COUNT(*) FROM {table}")).scalar_one())


# =============================================================================== re-score


def _rescore(ev: Ev, cid: str, body: Any, fake: Any) -> dict[str, Any]:
    s = get_wsp_settings().model_copy(update={"miworkbench_api_url": "http://miworkbench.test"})
    with ev.world.factory() as session:
        out = evaluate.rescore(session, cid, body, settings=s, transport=fake.transport())
        session.commit()
        return out


class TestRescore:
    def test_a_rescore_is_a_new_verdict_and_never_replaces_the_runs(self, ev: Ev) -> None:
        cid, sha = ev.candidate()
        fake = scorer(ev)
        first = ev.evaluate(cid, sha, fake)
        uses = ev.uses()
        again = _rescore(ev, cid, {"min_gain_pp": 40.0, "B": 300}, fake)
        _validate_verdict(again)
        assert again["verdict_id"] != first["verdict_id"]
        assert again["rescore"] == {
            "of_request_sha256": sha,
            "settings": {"min_gain_pp": 40.0, "B": 300},
        }
        assert again["request_sha256"] == evaluate.rescore_digest(sha, again["rescore"]["settings"])
        assert again["B"] == 300 and again["min_gain_pp"] == 40.0
        # The candidate and every control head were scored again (the parent rides each call).
        sent = {h["label"] for h in fake.requests[-1]["heads"]}
        assert {"parent", "candidate", "control"} <= sent
        # A 40-point floor turns the first verdict's improvement down: the settings decided it.
        assert first["value"] == "improved" and again["value"] != "improved"
        # Each call is a held-out use.
        assert all(ev.uses()[name] == n + 1 for name, n in uses.items())
        # The run's verdict is still the one the run's digest names.
        client, _ = _client(ev)
        got = client.get(f"/api/v1/wsp/candidates/{cid}/verdict").json()
        assert got["verdict_id"] == first["verdict_id"]
        assert ev.evaluate(cid, sha, fake)["verdict_id"] == first["verdict_id"]
        assert ev.verdicts() == 2

    def test_the_same_settings_again_make_no_call(self, ev: Ev) -> None:
        cid, _ = ev.candidate()
        fake = scorer(ev)
        one = _rescore(ev, cid, {"B": 250}, fake)
        calls = fake.calls
        two = _rescore(ev, cid, {"B": 250}, fake)
        assert two["verdict_id"] == one["verdict_id"] and fake.calls == calls
        other = _rescore(ev, cid, {"B": 260}, fake)
        assert other["verdict_id"] != one["verdict_id"] and fake.calls > calls

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"nope": 1},
            {"B": 50},
            {"B": True},
            {"min_gain_pp": 51},
            {"primary_sets": []},
            {"primary_sets": ["not_a_set"]},
            {"guards": [{"metric": "made_up", "set": "*", "tolerance": 1}]},
        ],
    )
    def test_a_bad_setting_is_refused_before_any_call(self, ev: Ev, body: dict[str, Any]) -> None:
        cid, _ = ev.candidate()
        fake = scorer(ev)
        with pytest.raises(Refusal) as caught:
            _rescore(ev, cid, body, fake)
        assert caught.value.code == "validation_failed"
        assert fake.calls == 0 and ev.verdicts() == 0

    def test_the_routes_rescore_and_list(self, ev: Ev, monkeypatch: pytest.MonkeyPatch) -> None:
        cid, sha = ev.candidate()
        fake = scorer(ev)
        with fake.serve() as url:
            monkeypatch.setenv("MIWORKBENCH_API_URL", url)
            get_wsp_settings.cache_clear()
            client, _ = _client(ev)
            first = client.post(
                f"/api/v1/wsp/candidates/{cid}/evaluate", json={"request_sha256": sha}
            ).json()
            # 2026-12-26: the route queues; the task's body (rescore_jobs.execute) runs it.
            sent: list[str] = []
            monkeypatch.setattr(
                tasks.rescore_task, "delay", lambda job_id: sent.append(job_id), raising=False
            )
            answer = client.post(
                f"/api/v1/wsp/candidates/{cid}/rescore", json={"primary_sets": ["eval"], "B": 200}
            )
            assert answer.status_code == 202, answer.text
            assert sent == [answer.json()["job_id"]]
            get_wsp_settings.cache_clear()
            done = rescore_jobs.execute(sent[0], ev.world.factory, heartbeat_s=60)
        assert done["outcome"] == "done", done
        listed = client.get(f"/api/v1/wsp/candidates/{cid}/rescores").json()
        assert listed["count"] == 1
        assert listed["items"][0]["verdict_id"] == done["verdict_id"]
        assert listed["items"][0]["verdict_id"] != first["verdict_id"]
        assert listed["jobs"][0]["verdict_id"] == done["verdict_id"]


# =============================================================================== groups (D31)


def test_a_set_with_groups_breaks_its_result_down_by_group(ev: Ev) -> None:
    from wsp.models import WspCandidate

    cid, _ = ev.candidate()
    settings = get_wsp_settings().model_copy(update={"miworkbench_api_url": "http://x"})
    with ev.world.factory() as session:
        candidate = session.get(WspCandidate, cid)
        assert candidate is not None
        m = evaluate.material(session, settings, candidate)
        answer = scorer(ev).score(m.request)
        for one in answer["sets"]:
            if one["name"] == "eval":
                n = len(one["labels"])
                one["groups"] = {"key": "source", "ids": [f"g_{i % 3:016x}" for i in range(n)]}
        judged = evaluate.judge(answer, m, settings, evaluate.utcnow())
    _validate_verdict(judged.document)
    by_name = {s["name"]: s for s in judged.document["per_set"]}
    groups = by_name["eval"]["groups"]
    assert groups["key"] == "source" and groups["count"] == 3 and not groups["truncated"]
    assert [g["id"] for g in groups["items"]] == [f"g_{i:016x}" for i in range(3)]
    assert sum(g["rows"] for g in groups["items"]) == by_name["eval"]["rows"]
    assert {"parent", "candidate", "control"} <= set(groups["items"][0]["auroc"])
    assert "groups" not in by_name["everyday"]
