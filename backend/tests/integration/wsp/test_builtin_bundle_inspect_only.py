"""ENH-014 PW4-D1 (FR-PW4-25): D5 holds by code on the built-in bundle.

D5 says every WSP candidate is judged in miWorkbench. That held for every imported bundle, but not
for the endpoint protocol test's own bundle (owner ``miforge``, ``wsp.protocol_test``): before this
train ``POST /wsp/runs`` and ``POST /wsp/runs/validate`` accepted ``repair`` and ``create`` on it
(the FPRD's scratch check saw 201 and 200 for both), buying a candidate whose held-out views exist
nowhere. ``wsp.runs.prepare_start`` now refuses ``wsp_builtin_bundle_inspect_only`` (409), and
``create_rerun`` refuses a program stored before the refusal existed.

The world is the protocol test's own (``gw``): the built-in bundle is stored by its real writer, the
protocol-test route.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from tests.integration.wsp.test_protocol_test import _test, gw  # noqa: F401
from tests.integration.wsp.test_wsp_approvals import AGENT
from tests.integration.wsp.test_wsp_approvals import World as GateWorld
from tests.integration.wsp.test_wsp_approvals import world as gate_world  # noqa: F401
from wsp import protocol_test
from wsp.models import WspBundle, WspProgram, WspRun


def _builtin_body(world: GateWorld, kind: str) -> dict[str, Any]:
    """The protocol test's own start body, with ``kind`` changed: the run an operator or agent
    could file by hand on the built-in bundle."""
    r = _test(world, "ep-local", {})
    assert r.status_code == 201, r.text
    with Session(world.engine) as s:
        bundle = s.scalar(
            sa.select(WspBundle).where(WspBundle.owner == protocol_test.BUILTIN_OWNER)
        )
        assert bundle is not None
        body = protocol_test.start_body("ep-local", bundle, None)
    return {**body, "kind": kind, "caller_ref": f"pw4-{kind}"}


def _runs(world: GateWorld) -> int:
    with world.engine.connect() as conn:
        return int(conn.execute(sa.text("SELECT count(*) FROM mf_wsp_runs")).scalar_one())


@pytest.mark.parametrize("kind", ["repair", "create"])
@pytest.mark.parametrize("route", ["/api/v1/wsp/runs", "/api/v1/wsp/runs/validate"])
def test_a_candidate_run_on_the_built_in_bundle_is_refused_and_stores_nothing(
    gw: GateWorld,  # noqa: F811
    kind: str,
    route: str,
) -> None:
    body = _builtin_body(gw, kind)
    before = _runs(gw)
    r = gw.client.post(route, json=body)
    assert r.status_code == 409, r.text
    error = r.json()["error"]
    assert error["code"] == "wsp_builtin_bundle_inspect_only"
    assert error["details"] == {"bundle_id": protocol_test.BUNDLE_ID, "kind": kind}
    assert _runs(gw) == before


def _approvals(world: GateWorld) -> int:
    with world.engine.connect() as conn:
        return int(conn.execute(sa.text("SELECT count(*) FROM mf_approvals")).scalar_one())


@pytest.mark.parametrize("kind", ["repair", "create"])
def test_an_agents_candidate_run_on_the_built_in_bundle_files_no_approval(
    gw: GateWorld,  # noqa: F811
    kind: str,
) -> None:
    """Train PW4 review: an agent's start is gated (``wsp_session``), and the gate's validator is
    ``prepare_start`` too, so the refusal comes before an approval is filed: the operator is
    never asked to approve a run that would be refused when it executes."""
    body = _builtin_body(gw, kind)
    runs, approvals = _runs(gw), _approvals(gw)
    r = gw.client.post("/api/v1/wsp/runs", json=body, headers=AGENT)
    assert r.status_code == 409, r.text
    assert r.json()["error"]["code"] == "wsp_builtin_bundle_inspect_only"
    assert (_runs(gw), _approvals(gw)) == (runs, approvals)


def test_an_inspect_on_the_built_in_bundle_still_queues(gw: GateWorld) -> None:  # noqa: F811
    body = _builtin_body(gw, "inspect")
    assert gw.client.post("/api/v1/wsp/runs/validate", json=body).status_code == 200
    before = _runs(gw)
    r = gw.client.post("/api/v1/wsp/runs", json=body)
    assert r.status_code == 201, r.text
    assert _runs(gw) == before + 1


def _stored_program(world: GateWorld, operation: str) -> str:
    """A program row whose first run is on the built-in bundle with ``operation``: the state a
    program run filed BEFORE the refusal existed leaves (the run row is the protocol test's own,
    re-labelled; nothing else in this world can now make one)."""
    r = _test(world, "ep-local", {"caller_ref": f"legacy-{operation}"})
    assert r.status_code == 201, r.text
    run_id = r.json()["run_id"]
    sha = ("a" if operation == "repair" else "b") * 64
    with Session(world.engine) as s, s.begin():
        s.execute(
            sa.update(WspRun)
            .where(WspRun.run_id == run_id)
            .values(operation=operation, style="program")
        )
        s.add(
            WspProgram(
                program_sha256=sha,
                first_run_id=run_id,
                bytes=1,
                created_at=dt.datetime.now(dt.UTC),
            )
        )
    return sha


def test_a_rerun_of_a_pre_fix_repair_program_on_the_built_in_bundle_is_refused(
    gw: GateWorld,  # noqa: F811
) -> None:
    sha = _stored_program(gw, "repair")
    before = _runs(gw)
    r = gw.client.post(
        f"/api/v1/wsp/programs/{sha}/rerun", json={"support_set": {"kind": "practice"}}
    )
    assert r.status_code == 409, r.text
    assert r.json()["error"]["code"] == "wsp_builtin_bundle_inspect_only"
    assert _runs(gw) == before


def test_a_rerun_of_an_inspect_program_on_the_built_in_bundle_queues(
    gw: GateWorld,  # noqa: F811
) -> None:
    sha = _stored_program(gw, "inspect")
    before = _runs(gw)
    r = gw.client.post(
        f"/api/v1/wsp/programs/{sha}/rerun", json={"support_set": {"kind": "practice"}}
    )
    assert r.status_code == 201, r.text
    assert _runs(gw) == before + 1
