"""Each of the four practice-measure callers sends barrier heads to the card (034 FTASKS 11.9,
4.5's pattern; FTDD §6.4a): a ``barrier_probe`` evaluation, the qualification at intake, the
import's parity check and a re-score each reach a RECORDING fake ``DevicePractice`` (on torch's
CPU device: CI has no CUDA) with the barrier heads, and record the card as ``measure_device``.

RW: delete the ``barrier_probe/v1`` row of ``practice_device.DEVICE_KINDS`` and these four go red
(the card refuses ``wsp_phase_not_enabled``, not a fallback code).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from core import runtime_settings
from tests.integration.wsp.test_practice_device_mlp_callers import Recorded, _json, install
from tests.integration.wsp.test_scripted_session_nonlinear import (
    BarrierEv,
    BarrierStub,
    barrier_world,
    provisional_part,
)

__all__ = ["provisional_part"]

#: The tensors every barrier head carries (two of them), and the linear probe's that none does.
BARRIER_NAMES = ("barrier.0.layers.0.weight", "barrier.2.layers.2.bias")


@pytest.fixture()
def barrier_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[BarrierEv]:
    yield from barrier_world(tmp_path, monkeypatch, "fewer_false_fires")


def _barrier_heads(recorded: Recorded) -> None:
    assert recorded.calls, "nothing reached the card"
    assert recorded.kinds() == {"barrier_probe/v1"}
    for _kind, _n, names in recorded.calls:
        assert set(BARRIER_NAMES) <= set(names) and "weight" not in names, names


def test_the_qualification_at_intake_measures_barrier_heads_on_the_card(
    barrier_one: BarrierEv, monkeypatch: pytest.MonkeyPatch
) -> None:
    card, recorded = install(monkeypatch)
    barrier_one.candidate()
    # The parent's and the candidate's practice AUROC: one head each, two calls.
    assert [(c[0], c[1]) for c in recorded.calls] == [
        ("barrier_probe/v1", 1),
        ("barrier_probe/v1", 1),
    ]
    _barrier_heads(recorded)
    with barrier_one.world.engine.connect() as conn:
        device = conn.execute(sa.text("SELECT practice_device FROM mf_wsp_runs")).scalar_one()
    assert _json(device) == card.record()


def test_a_barrier_evaluation_measures_its_controls_on_the_card(
    barrier_one: BarrierEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    card, recorded = install(monkeypatch)
    cid, sha = barrier_one.candidate()
    recorded.calls.clear()  # the intake's qualification
    stub = BarrierStub(barrier_one.manifest["heldout_ref"], "fewer_false_fires")
    verdict = barrier_one.evaluate(cid, sha, stub)
    # Two streamed passes: the parent, the candidate and the 2K scale probes, then the controls.
    assert len(recorded.calls) == 2
    assert recorded.calls[0][1] == 2 + 2 * 2
    _barrier_heads(recorded)
    assert verdict["control_selection"]["measure_device"] == card.record()
    assert verdict["value"] == "improved", verdict["reasons"]


def test_a_barrier_rescore_measures_on_the_card_and_records_it(
    barrier_one: BarrierEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.integration.wsp.test_evaluate import _client
    from wsp import rescore_jobs, tasks
    from wsp.settings import get_wsp_settings

    monkeypatch.setattr(
        tasks.rescore_task,
        "delay",
        lambda *a, **k: type("R", (), {"id": "celery-task-1"})(),
        raising=False,
    )
    card, recorded = install(monkeypatch)
    cid, _ = barrier_one.candidate()
    recorded.calls.clear()
    client, _ = _client(barrier_one)  # type: ignore[arg-type]
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300})
    assert job.status_code == 202, job.text
    settings = get_wsp_settings().model_copy(
        update={"miworkbench_api_url": "http://miworkbench.test"}
    )
    stub = BarrierStub(barrier_one.manifest["heldout_ref"], "fewer_false_fires")
    out = rescore_jobs.execute(
        job.json()["job_id"],
        barrier_one.world.factory,
        settings=settings,
        transport=stub.transport(),
        heartbeat_s=60,
    )
    assert out["outcome"] == "done", out
    assert len(recorded.calls) == 2 and len(stub.requests) == 1
    _barrier_heads(recorded)
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job.json()['job_id']}").json()
    assert got["measure_device"] == card.record()


def test_the_import_parity_check_scores_the_barrier_head_on_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.integration.wsp.test_bundle_import import Env
    from tests.support.fake_miworkbench import FakeMiWorkbench
    from wsp.fixture_bundle import make_barrier_bundle

    # A runtime setting (IC-6), read through effective_settings: set the override.
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_barrier_enabled": True})
    env = Env(tmp_path)
    env.bundle = make_barrier_bundle(tmp_path / "barrier")
    env.fake = FakeMiWorkbench(env.bundle)
    try:
        card, recorded = install(monkeypatch)
        outcome, row = env.run()
        assert outcome == "imported", row.get("import_failure")
        # One call: the parity rows, the bundle's own head.
        assert [(c[0], c[1]) for c in recorded.calls] == [("barrier_probe/v1", 1)]
        _barrier_heads(recorded)
        assert _json(row["parity_device"]) == card.record()
    finally:
        env.engine.dispose()


def test_a_new_barrier_rescore_is_refused_while_the_setting_is_off(
    barrier_one: BarrierEv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D50c (operator, 2026-12-28; review 034-B): while ``wsp_barrier_enabled`` is off a NEW
    barrier re-score is refused ``wsp_phase_not_enabled`` (the start path's refusal) and no job
    row is written; turned back on, the same request is queued once."""
    from tests.integration.wsp.test_evaluate import _client
    from wsp import tasks

    sent: list[Any] = []
    monkeypatch.setattr(
        tasks.rescore_task,
        "delay",
        lambda *a, **k: sent.append(a) or type("R", (), {"id": "celery-task-1"})(),
        raising=False,
    )
    cid, _ = barrier_one.candidate()
    client, _ = _client(barrier_one)  # type: ignore[arg-type]
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_barrier_enabled": False})
    off = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300})
    assert off.status_code == 409, off.text
    assert "wsp_phase_not_enabled" in off.text and "WSP_BARRIER_ENABLED" in off.text, off.text
    with barrier_one.world.engine.connect() as conn:
        jobs = conn.execute(sa.text("SELECT count(*) FROM mf_wsp_rescore_jobs")).scalar_one()
    assert jobs == 0 and sent == []
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_barrier_enabled": True})
    on = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300})
    assert on.status_code == 202, on.text
    assert len(sent) == 1
