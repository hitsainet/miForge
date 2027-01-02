"""G-B3 again at push (feature 034-B; FR-034.32; FTASKS 12.5; FTDD 6.8 step 5).

``dispatch._refusal`` re-runs ``freeze.check_barrier_sensitivity`` on the STORED bundle snapshot
before an external barrier run is pushed: a run frozen while the operator's mark stood, whose
stored snapshot no longer carries it, fails ``wsp_sensitivity_raised`` before any boot is
consumed. The live read still applies (``unknown`` refuses). A local run is untouched.

Control (the 034-B kind report): NC M22, the re-check removed from ``dispatch._refusal``, turns the
mark-removed test red.
"""

from __future__ import annotations

import json
from typing import Any

import sqlalchemy as sa

from tests.integration.wsp.barrier_env import barrier_world as barrier_world  # the fixture
from tests.integration.wsp.test_dispatch import FakeWorker, World, _j

BarrierWorld = tuple[World, dict[str, Any]]
DATASET = {"source": "midataworks", "ref": "dsv_1", "value": "not_sensitive"}
FLOOR = {"source": "barrier_floor", "ref": None, "value": "not_sensitive"}


def _store_basis(world: World, manifest: dict[str, Any], *basis: dict[str, Any]) -> None:
    """The stored snapshot's basis replaced after the freeze (the mark lost)."""
    changed = {**manifest, "sensitivity": {"value": "not_sensitive", "basis": list(basis)}}
    with world.engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE mf_wsp_bundles SET manifest = :m WHERE bundle_sha256 = :s"),
            {"m": json.dumps(changed), "s": manifest["bundle_sha256"]},
        )


def _refused_before_any_boot(world: World, run_id: str) -> FakeWorker:
    worker = FakeWorker()
    assert world.drive(worker) == [f"refused:{run_id}:wsp_sensitivity_raised"]
    assert "push" not in worker.names() and world.boots() == 0
    run = world.run(run_id)
    assert run["status"] == "failed" and run["gateway_token_sha256"] is None
    return worker


def test_an_external_barrier_run_with_the_mark_is_pushed(barrier_world: BarrierWorld) -> None:
    world, _manifest = barrier_world
    run_id = world.queue("ep-ext")
    assert world.drive(FakeWorker()) == [f"pushed:{run_id}"]
    assert world.reads == [run_id]


def test_the_mark_removed_after_the_freeze_fails_the_run_before_the_push(
    barrier_world: BarrierWorld,
) -> None:
    world, manifest = barrier_world
    run_id = world.queue("ep-ext")
    _store_basis(world, manifest, DATASET)
    _refused_before_any_boot(world, run_id)
    failure = _j(world.run(run_id)["failure"])
    assert failure["code"] == "wsp_sensitivity_raised"
    assert "operator's not_sensitive mark" in failure["message"]


def test_a_floor_entry_added_after_the_freeze_fails_the_run(
    barrier_world: BarrierWorld,
) -> None:
    world, manifest = barrier_world
    run_id = world.queue("ep-ext")
    _store_basis(world, manifest, *manifest["sensitivity"]["basis"], FLOOR)
    _refused_before_any_boot(world, run_id)


def test_a_live_unknown_fails_an_external_barrier_run(barrier_world: BarrierWorld) -> None:
    world, _manifest = barrier_world
    run_id = world.queue("ep-ext")
    world.sensitivity = "unknown"
    _refused_before_any_boot(world, run_id)


def test_a_local_barrier_run_is_not_held_by_the_mark(barrier_world: BarrierWorld) -> None:
    world, manifest = barrier_world
    run_id = world.queue("ep-local")
    _store_basis(world, manifest, DATASET)
    assert world.drive(FakeWorker()) == [f"pushed:{run_id}"]
    assert world.reads == []
