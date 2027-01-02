"""Each of the four practice-measure callers sends MLP heads to the card (034 FTASKS 4.5, D29;
FTDD §6.4a): an ``mlp_probe`` evaluation, the qualification at intake, the import's parity check
and a re-score each reach a RECORDING fake ``DevicePractice`` (on torch's CPU device: CI has no
CUDA) with the MLP heads, and record the card as ``measure_device``.

RW: delete the ``mlp_probe/v1`` row of ``practice_device.DEVICE_KINDS`` and these four go red
(the card refuses ``wsp_phase_not_enabled``, not a fallback code). Before 034 that was the state
of every MLP head on a CUDA host (defect 0.5(f)).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from core import runtime_settings
from tests.integration.wsp.test_scripted_session_nonlinear import (
    MlpEv,
    StubScorer,
    mlp_ev,
    mlp_truth,
    provisional_part,
)
from tests.support import fake_card

__all__ = ["mlp_ev", "provisional_part"]


@dataclass
class Recorded:
    """Every ``DevicePractice.scores`` call: ``(function kind, heads, sorted tensor names)``."""

    calls: list[tuple[str, int, tuple[str, ...]]] = field(default_factory=list)

    def kinds(self) -> set[str]:
        return {c[0] for c in self.calls}


def install(monkeypatch: pytest.MonkeyPatch) -> tuple[fake_card.FakeCard, Recorded]:
    from wsp import practice_device

    card = fake_card.install(monkeypatch)
    fake_card.spy_lease(monkeypatch)
    recorded = Recorded()
    on_card = practice_device.DevicePractice  # fake_card's subclass on torch's CPU device

    class Recording(on_card):  # type: ignore[misc, valid-type]
        def scores(self, heads: list[Any], **kwargs: Any) -> Any:
            names = tuple(sorted({n for h in heads for n in h}))
            recorded.calls.append((str(self.function.get("kind")), len(heads), names))
            return super().scores(heads, **kwargs)

    monkeypatch.setattr(practice_device, "DevicePractice", Recording)
    return card, recorded


def _mlp_heads(recorded: Recorded) -> None:
    assert recorded.calls, "nothing reached the card"
    assert recorded.kinds() == {"mlp_probe/v1"}
    for _kind, _n, names in recorded.calls:
        assert "layers.0.weight" in names and "weight" not in names


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def test_the_qualification_at_intake_measures_mlp_heads_on_the_card(
    mlp_ev: MlpEv, monkeypatch: pytest.MonkeyPatch
) -> None:
    card, recorded = install(monkeypatch)
    mlp_ev.candidate()
    # The parent's and the candidate's practice AUROC: one head each, two calls.
    assert [(c[0], c[1]) for c in recorded.calls] == [("mlp_probe/v1", 1), ("mlp_probe/v1", 1)]
    _mlp_heads(recorded)
    with mlp_ev.world.engine.connect() as conn:
        device = conn.execute(sa.text("SELECT practice_device FROM mf_wsp_runs")).scalar_one()
    assert _json(device) == card.record()


def test_an_mlp_evaluation_measures_its_controls_on_the_card(
    mlp_ev: MlpEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    card, recorded = install(monkeypatch)
    cid, sha = mlp_ev.candidate()
    recorded.calls.clear()  # the intake's qualification
    verdict = mlp_ev.evaluate(cid, sha, StubScorer(mlp_ev.manifest["heldout_ref"], mlp_truth()))
    # Two streamed passes (``streamed_controls``): the parent, the candidate and the 2K scale
    # probes, then the controls at every ladder strength.
    assert len(recorded.calls) == 2
    assert recorded.calls[0][1] == 2 + 2 * 2
    _mlp_heads(recorded)
    assert verdict["control_selection"]["measure_device"] == card.record()


def test_an_mlp_rescore_measures_on_the_card_and_records_it(
    mlp_ev: MlpEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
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
    cid, _ = mlp_ev.candidate()
    recorded.calls.clear()
    client, _ = _client(mlp_ev)  # type: ignore[arg-type]
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300})
    assert job.status_code == 202, job.text
    settings = get_wsp_settings().model_copy(
        update={"miworkbench_api_url": "http://miworkbench.test"}
    )
    stub = StubScorer(mlp_ev.manifest["heldout_ref"], mlp_truth())
    out = rescore_jobs.execute(
        job.json()["job_id"],
        mlp_ev.world.factory,
        settings=settings,
        transport=stub.transport(),
        heartbeat_s=60,
    )
    assert out["outcome"] == "done", out
    assert len(recorded.calls) == 2 and len(stub.requests) == 1
    _mlp_heads(recorded)
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job.json()['job_id']}").json()
    assert got["measure_device"] == card.record()


def test_the_import_parity_check_scores_the_mlp_head_on_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.integration.wsp.test_bundle_import import Env
    from tests.support.fake_miworkbench import FakeMiWorkbench
    from wsp.fixture_bundle import make_mlp_bundle

    # A runtime setting (IC-6), read through effective_settings: set the override, not

    # the cached environment. monkeypatch restores the dict after the test.

    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_mlp_enabled": True})
    env = Env(tmp_path)
    env.bundle = make_mlp_bundle(tmp_path / "mlp", rule="max")
    env.fake = FakeMiWorkbench(env.bundle)
    try:
        card, recorded = install(monkeypatch)
        outcome, row = env.run()
        assert outcome == "imported", row.get("import_failure")
        # One call: the parity rows, the bundle's own head.
        assert [(c[0], c[1]) for c in recorded.calls] == [("mlp_probe/v1", 1)]
        _mlp_heads(recorded)
        assert _json(row["parity_device"]) == card.record()
    finally:
        env.engine.dispose()
