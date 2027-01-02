"""No unannounced load (024 FR-024.10, PD-024-2; FTDD §6.4).

Loading weights into miServer changes what every lens there is checked against. miForge has no
load surface: the only ``load`` it sends is the attached run's **rollback**
(``training/hotupdate/barrier.py`` ``_recover``), restoring the checkpoint saved before a commit
that could not complete, and that run was approved under ``hotupdate_attach``. 024-2 puts
``jlens_impact`` (what will go stale) in that approval's summary (FR-024.9, task 8.3).

1. **The load call sites, by AST over ``backend/src``:** exactly one ``.call("load", …)``, in
   ``_recover``, under the ``ROLLBACK`` branch; no ``.call`` with a computed op except the
   declared ones (none reaches the hot-update client); the path ``/api/weights/load`` appears
   only in the client's op table and in operator instructions miForge cannot perform.
2. **The live executors:** the gated routes whose action or escalation is ``hotupdate_attach``
   are exactly the four below, read from ``EXECUTORS`` in the app ``create_app`` builds.
3. **Their summaries carry ``jlens_impact``**, driven through the real routes as an agent
   (task 8.3; a strict xfail in 024-1, flipped in 024-2).

This file is under ``tests/integration`` (the FTID lists ``tests/unit``) because part 3 drives
the gated routes through the ``world`` fixture, which needs the test database.

Controls (024 build record): M15 plants a second ``self.client.call("load", …)``; M15b moves the
rollback's load out of the ``ROLLBACK`` branch.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from tests.support.approval_world import AGENT, World, chain_spec, definition, submit_body

SRC = Path(__file__).resolve().parents[2] / "src"
LOAD_PATH = "/api/weights/load"

#: ``.call(<computed op>, …)`` sites, and why none reaches the hot-update client.
DYNAMIC_CALLS: dict[tuple[str, str], str] = {
    ("wsp_worker/miwsp_engine/session.py", "self.toolbox"): (
        "the WSP engine's observation-tool box; it holds no miServer client"
    ),
}
#: Files where the load path may appear as a string, and why.
LOAD_PATH_TEXT: dict[str, str] = {
    "training/hotupdate/client.py": "the op table, OPS['load']",
    "training/hotupdate/resume.py": "an operator instruction (miforge_can_perform_it=False)",
}
#: The gated routes that attach to miServer: action or escalation ``hotupdate_attach``.
ATTACH_EXECUTORS = {
    "api.v1.endpoints.chains.create_chain",
    "api.v1.endpoints.checkpoints.continue_run",
    "api.v1.endpoints.runs_acquisition.submit_run",
    "api.v1.endpoints.runs_loop.define_run",
}


def _modules() -> list[tuple[str, ast.Module]]:
    out = []
    for path in sorted(SRC.rglob("*.py")):
        out.append((path.relative_to(SRC).as_posix(), ast.parse(path.read_text("utf-8"))))
    assert len(out) > 200, "the walk is not reading backend/src"
    return out


def _calls_with_parents(tree: ast.Module) -> list[tuple[ast.Call, list[ast.AST]]]:
    found: list[tuple[ast.Call, list[ast.AST]]] = []

    def visit(node: ast.AST, parents: list[ast.AST]) -> None:
        for child in ast.iter_child_nodes(node):
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "call"
                and child.args
            ):
                found.append((child, parents))
            visit(child, [*parents, child])

    visit(tree, [])
    return found


class TestTheLoadCallSites:
    def test_the_only_load_is_the_rollback(self) -> None:
        loads = []
        for name, tree in _modules():
            for call, parents in _calls_with_parents(tree):
                op = call.args[0]
                if isinstance(op, ast.Constant) and op.value == "load":
                    functions = [
                        p.name
                        for p in parents
                        if isinstance(p, ast.FunctionDef | ast.AsyncFunctionDef)
                    ]
                    branches = [ast.unparse(p.test) for p in parents if isinstance(p, ast.If)]
                    loads.append((name, functions[-1] if functions else None, branches))
        assert [(n, f) for n, f, _ in loads] == [("training/hotupdate/barrier.py", "_recover")], (
            f"load call sites {loads}: miForge sends 'load' only from the attached run's "
            f"rollback; any other site loads weights without an approval naming the lenses "
            f"it makes stale (FR-024.10)"
        )
        assert any(
            "Recovery.ROLLBACK" in branch for branch in loads[0][2]
        ), f"the rollback's load is not under the ROLLBACK branch: {loads[0][2]}"

    def test_no_computed_op_reaches_the_hotupdate_client(self) -> None:
        dynamic = set()
        for name, tree in _modules():
            for call, _ in _calls_with_parents(tree):
                if not isinstance(call.args[0], ast.Constant):
                    assert isinstance(call.func, ast.Attribute)
                    dynamic.add((name, ast.unparse(call.func.value)))
        assert dynamic == set(DYNAMIC_CALLS), (
            f".call(<computed op>) sites {sorted(dynamic)}: a computed op could be 'load'. "
            f"Declare each in DYNAMIC_CALLS with why it cannot reach the hot-update client."
        )

    def test_the_load_path_is_only_the_op_table_and_operator_text(self) -> None:
        holders = set()
        for name, tree in _modules():
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and LOAD_PATH in node.value
                ):
                    holders.add(name)
        assert holders == set(LOAD_PATH_TEXT), f"{LOAD_PATH} appears in {sorted(holders)}"

    def test_the_client_sends_load_by_its_op_table(self) -> None:
        from training.hotupdate import client

        assert client.OPS["load"][:2] == ("POST", LOAD_PATH)


class TestTheAttachApprovals:
    def test_the_attach_executors_are_the_four_routes(self, world: World) -> None:
        """Read through the routes ``create_app`` mounts, not the bare registry.

        ``EXECUTORS`` is a module global: a test that declares a gated route in the same worker
        (``tests/unit/test_agent_origin.py`` registers three ``hotupdate_attach`` ones) leaves its
        executor there, and a set read straight from the registry then fails under
        ``--dist loadfile`` depending on which files share a worker (024 review, F2).
        """
        from api.agent_origin import EXECUTORS
        from api.app import create_app
        from api.route_table import mounted_api_routes

        mounted = {
            key
            for route in mounted_api_routes(create_app())
            if (key := getattr(route.endpoint, "__mf_executor_key__", None)) is not None
        }
        assert len(mounted) > 10, "the route table is not the production one"
        attach = {
            key
            for key in mounted
            if "hotupdate_attach" in (EXECUTORS[key].action, EXECUTORS[key].escalation)
        }
        assert attach == ATTACH_EXECUTORS

    def test_every_attach_summary_carries_jlens_impact(
        self, world: World, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        summaries = _attach_summaries(world, monkeypatch)
        assert len(summaries) == len(ATTACH_EXECUTORS)
        missing = [route for route, summary in summaries.items() if "jlens_impact" not in summary]
        assert not missing, f"attach approvals without jlens_impact: {missing}"

    def test_every_attach_summary_names_what_goes_stale(
        self, world: World, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The block each route files is the one miServer's status gives, read once per route:
        presence alone let a placeholder pass for the continue and the chain (024 review, J1)."""
        from tests.support.fake_miserver_jlens import install

        fake = install(monkeypatch)
        summaries = _attach_summaries(world, monkeypatch)
        assert len(fake.requests) == len(ATTACH_EXECUTORS) == len(summaries)
        for route, summary in summaries.items():
            block = summary["jlens_impact"]
            assert (block["state"], block["reason"]) == ("known", None), route
            assert [w["id"] for w in block["watchlists"]] == ["wl-1", "wl-2"], route
            assert [p["id"] for p in block["profiles"]] == ["pr-1"], route


def _waits(response: Any, action: str) -> dict[str, Any]:
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] == "pending" and body["action"] == action, body
    return dict(body["summary"])


def _attach_summaries(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """The summary block of each attach approval, filed by an agent through the real route."""
    from services import run_continue
    from services.checkpoints import resume as resume_module
    from tests.support.jobs import insert_run

    with world.session() as session:
        insert_run(session, "run-existing", status="failed", last_step=12)

    def plan(run_id: str, **_: Any) -> Any:
        return resume_module.ResumePlan(
            run_id=run_id,
            source_run_id=run_id,
            step=10,
            directory=Path("/checkpoints") / run_id / "step-10",
            manifest={"weights_sha256": "c" * 64},
            base_model="base",
            parent=f"base:{run_id}:step-10",
            optimizer_state="restored",
            reason="trainer state present",
            steps_with_state=(10,),
            config_hash_changed=None,
            is_branch=False,
        )

    monkeypatch.setattr(resume_module, "continue_plan", plan)
    monkeypatch.setattr(run_continue, "submit_continue", lambda *a, **k: None)
    post = world.client.post
    chain = _waits(
        post("/api/v1/chains", json=chain_spec(first_mode="attach"), headers=AGENT),
        "hotupdate_attach",
    )
    return {
        "POST /api/v1/runs": _waits(
            post("/api/v1/runs", json=submit_body(mode="attach"), headers=AGENT),
            "hotupdate_attach",
        ),
        "POST /api/v1/runs/define": _waits(
            post("/api/v1/runs/define", json=definition(mode="attach"), headers=AGENT),
            "hotupdate_attach",
        ),
        "POST /api/v1/chains": chain["stage_0"],
        "POST /api/v1/runs/{run_id}/continue": _waits(
            post("/api/v1/runs/run-existing/continue", json={"submit": True}, headers=AGENT),
            "hotupdate_attach",
        ),
    }
