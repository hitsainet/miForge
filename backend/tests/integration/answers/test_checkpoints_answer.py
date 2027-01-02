"""``api.v1.endpoints.checkpoints``'s routes answer as the contract says (021 FR-021.13).

Checkpoints are written through the real writer (``tests.support.checkpoints``) under the
approval world's checkpoint root and indexed by the real ``reindex``. ``POST
/runs/{run_id}/continue`` is gated (``hotupdate_attach``, when it submits) and answers three
ways: the plan (200) and an agent's pending submit (202) on a load-mode run here, and the
submitted continue (202) on the attached run ``test_hotupdate_resume.py`` builds - the real
launcher, the real validator and the real attach pre-flight against the fake miServer surface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.integration.test_hotupdate_resume import RUN as ATTACHED_RUN
from tests.integration.test_hotupdate_resume import _submit
from tests.integration.test_hotupdate_resume import world as attached_world  # noqa: F401
from tests.support.answer_cases import answered, assert_covered, case
from tests.support.approval_world import AGENT, World
from tests.support.checkpoints import write_chain

ROUTER = "api.v1.endpoints.checkpoints"
RUN = "run-a"


def _chain(world: World, steps: tuple[int, ...] = (100, 200), *, status: str = "failed") -> Path:
    """A run row and its saves, each the previous one's child, indexed."""
    from services.reindex import reindex
    from tests.support.jobs import insert_run

    root = world.root / "checkpoints"
    root.mkdir(exist_ok=True)
    with world.session() as session:
        insert_run(session, RUN, status=status, last_step=max(steps))
        session.commit()
    write_chain(root, run_id=RUN, steps=steps)
    with world.session() as session:
        reindex(session, root=root)
        session.commit()
    return root


@case(ROUTER, "POST /api/v1/runs/{run_id}/checkpoints")
def test_request_checkpoint(world: World) -> None:
    from tests.support.jobs import insert_run

    with world.session() as session:
        insert_run(session, RUN, status="running", last_step=12)
        session.commit()
    answered(
        "POST /api/v1/runs/{run_id}/checkpoints",
        world.client.post(f"/api/v1/runs/{RUN}/checkpoints"),
    )


@case(ROUTER, "GET /api/v1/checkpoints")
def test_list_all_checkpoints(world: World) -> None:
    _chain(world)
    body = answered("GET /api/v1/checkpoints", world.client.get("/api/v1/checkpoints"))
    assert body["count"] == 2


@case(ROUTER, "GET /api/v1/runs/{run_id}/checkpoints")
def test_list_run_checkpoints(world: World) -> None:
    _chain(world)
    body = answered(
        "GET /api/v1/runs/{run_id}/checkpoints",
        world.client.get(f"/api/v1/runs/{RUN}/checkpoints"),
    )
    assert body["latest_step"] == 200 and len(body["checkpoints"]) == 2


def test_an_adapter_runs_checkpoint_list_answers_its_adapters(world: World) -> None:
    """2026-12-24 (defect 3): an adapter run saves adapters, not checkpoints; the run's list
    answers them, newest first, and points at forge_list_adapters."""
    from services.reindex import reindex
    from tests.support.db import adapter_manifest, write_adapter
    from tests.support.jobs import insert_run

    root = world.root / "checkpoints"
    root.mkdir(exist_ok=True)
    with world.session() as session:
        insert_run(session, "run-ad", status="completed", last_step=20)
        session.commit()
    for step in (10, 20):
        write_adapter(
            root,
            adapter_manifest(run_id="run-ad", step=step),
            relative=f"run-ad/adapters/step-{step:06d}",
        )
    with world.session() as session:
        reindex(session, root=root)
        session.commit()
    body = answered(
        "GET /api/v1/runs/{run_id}/checkpoints",
        world.client.get("/api/v1/runs/run-ad/checkpoints"),
    )
    assert body["checkpoints"] == []
    assert [(a["step"], a["name"]) for a in body["adapters"]] == [
        (20, "LFM2-1.2B:run-ad:adapter-20"),
        (10, "LFM2-1.2B:run-ad:adapter-10"),
    ]
    assert [(n["tool"], n["args"]) for n in body["next_steps"]] == [
        ("forge_list_adapters", {"run_id": "run-ad"})
    ]


@case(ROUTER, "GET /api/v1/runs/{run_id}/checkpoints/{step}")
def test_get_checkpoint(world: World) -> None:
    _chain(world)
    answered(
        "GET /api/v1/runs/{run_id}/checkpoints/{step}",
        world.client.get(f"/api/v1/runs/{RUN}/checkpoints/200"),
    )


@case(ROUTER, "GET /api/v1/runs/{run_id}/checkpoints/{step}/lineage")
def test_get_lineage(world: World) -> None:
    _chain(world)
    body = answered(
        "GET /api/v1/runs/{run_id}/checkpoints/{step}/lineage",
        world.client.get(f"/api/v1/runs/{RUN}/checkpoints/200/lineage"),
    )
    assert len(body["nodes"]) == 2


@case(ROUTER, "POST /api/v1/runs/{run_id}/checkpoints/{step}/verify")
def test_verify_checkpoint(world: World) -> None:
    _chain(world)
    answered(
        "POST /api/v1/runs/{run_id}/checkpoints/{step}/verify",
        world.client.post(f"/api/v1/runs/{RUN}/checkpoints/200/verify"),
    )


@case(ROUTER, "POST /api/v1/runs/{run_id}/checkpoints/{step}/branch")
def test_branch_run(world: World) -> None:
    _chain(world)
    answered(
        "POST /api/v1/runs/{run_id}/checkpoints/{step}/branch",
        world.client.post(f"/api/v1/runs/{RUN}/checkpoints/100/branch", json={"run_id": "run-b"}),
    )


@case(ROUTER, "POST /api/v1/runs/{run_id}/continue")
def test_continue_plan_and_an_agents_pending_submit(world: World) -> None:
    """The operator's plan (200) and an agent's submit (the gate's pending 202), both from the
    real ``continue_plan`` over the real chain."""
    _chain(world)
    key = "POST /api/v1/runs/{run_id}/continue"
    url = f"/api/v1/runs/{RUN}/continue"
    plan = answered(key, world.client.post(url, json={}))
    assert plan["plan"]["step"] == 200
    answered(key, world.client.post(url, json={"submit": True}, headers=AGENT), pending=True)


@case(ROUTER, "POST /api/v1/runs/{run_id}/continue")
def test_continue_submitted(attached_world: dict[str, Any]) -> None:  # noqa: F811
    """The operator's submit of an attached run's continue: the real launcher's 202."""
    body = answered("POST /api/v1/runs/{run_id}/continue", _submit(attached_world))
    assert body["submitted"] is True and attached_world["enqueued"] == [ATTACHED_RUN]


@case(
    ROUTER,
    "POST /api/v1/checkpoints/save-base",
    "GET /api/v1/checkpoints/save-base",
    "GET /api/v1/checkpoints/save-base/{job_id}",
)
def test_save_base_queued_deduplicated_followed_and_an_agents_pending(
    world: World, monkeypatch: Any
) -> None:
    """The operator's save (the route's own 202), the same save again while it is in flight
    (the SAME job back, nothing queued: a proxy timeout plus a retry queued two on
    2026-12-25), the job read by id and listed, and an agent's (the gate's pending 202). The
    preflight reads a real model directory on the GPU host, so it is replaced by its answer."""
    from types import SimpleNamespace

    from api.v1.endpoints import checkpoints as endpoint
    from services.checkpoints import save_base

    monkeypatch.setattr(
        save_base,
        "preflight",
        lambda **kw: {
            "source_kind": "local_directory",
            "source": kw["path"],
            "revision_requested": None,
            "revision_resolved": None,
            "param_count": 1,
            "hub_access": None,
        },
    )
    sent: list[Any] = []
    monkeypatch.setattr(
        endpoint, "enqueue_save_base", lambda *a: sent.append(a) or SimpleNamespace(id="t-1")
    )
    key = "POST /api/v1/checkpoints/save-base"
    params = {"path": "/data/checkpoints/base"}
    body = answered(key, world.client.post("/api/v1/checkpoints/save-base", params=params))
    assert body["queued"] is True and body["task_id"] == "t-1" and len(sent) == 1
    assert body["deduplicated"] is False and body["save_status"] == "queued"
    job_id = body["job_id"]
    # The job id reaches the worker: without it nothing could record the outcome.
    assert sent[0] == ("/data/checkpoints/base", None, None, None, job_id)

    again = answered(key, world.client.post("/api/v1/checkpoints/save-base", params=params))
    assert again["job_id"] == job_id and again["deduplicated"] is True
    assert len(sent) == 1, "a second identical save while one is queued must queue nothing"

    one = answered(
        "GET /api/v1/checkpoints/save-base/{job_id}",
        world.client.get(f"/api/v1/checkpoints/save-base/{job_id}"),
    )
    assert one["status"] == "queued" and one["task_id"] == "t-1"
    listed = answered(
        "GET /api/v1/checkpoints/save-base", world.client.get("/api/v1/checkpoints/save-base")
    )
    assert [j["job_id"] for j in listed["jobs"]] == [job_id]
    missing = world.client.get("/api/v1/checkpoints/save-base/sbj_nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "save_base_job_not_found"

    answered(
        key,
        world.client.post(
            "/api/v1/checkpoints/save-base", params={"path": "/data/other"}, headers=AGENT
        ),
        pending=True,
    )
    assert len(sent) == 1


def test_every_route_of_the_router_has_a_case() -> None:
    assert_covered(ROUTER)
