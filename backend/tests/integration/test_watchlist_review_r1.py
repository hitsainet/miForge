"""027 review R1 (2026-12-19) at run level: the ad-hoc score reaches the worker (#3, M11), the
acquisition is released once when the watchlist refuses a continue (#2), a run-end clears an
unserved request (M10), the concept is re-checked at pin time (#7), and a resumed run's freshness
counts from its first pin (#9).

Controls are recorded in ``0xcc/reviews/027_review_R1_2026-12-19.md``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from core.errors import Refusal
from services import watchlist_run, watchlist_source
from services.scoring.settings import reset_scoring_settings
from tests.integration import test_in_process_provider_wiring as provider_rig
from tests.integration.answers import _runs_scenario as scenario
from tests.integration.test_in_process_provider_wiring import RECORD, Model
from tests.integration.test_in_process_provider_wiring import drive as drive_run
from tests.support import watchlist_fixtures as wf
from tests.support.approval_world import World
from tests.support.loop_fakes import FakeEmit, FakeEvaluate, FakeStep, boundary_context
from training import run_log, tasks
from training.acquisition.base import AcquiredModel
from training.boundary import run_boundary
from training.watchlist import hook, wiring
from training.watchlist.tables import WATCHLIST_SCORE_REQUESTS, WATCHLIST_SCORES

#: drive_run's rig from the in-process provider test (real loop, narrowest tensor fakes).
rig = provider_rig.rig
unbound = provider_rig.unbound


class _Record:
    source_kind = "hub"
    source_repo = "example-org/example-model"
    base_model = "example-org/example-model"
    source_revision_resolved = "a1" * 20


@pytest.fixture
def pinned_setup(monkeypatch):
    monkeypatch.setenv("ACTIVATION_SOURCE_BASE_URL", "http://source.invalid:9000")
    reset_scoring_settings()
    source = wf.served()
    yield wiring.WatchlistSetup(
        sample={"part_id": "part-1", "split": None, "size": 2, "seed": 3},
        every=1000,
        pinned=watchlist_source.pin(wf.block(), transport=source.transport()),
        prompts=list(wf.PROMPTS),
    )
    reset_scoring_settings()


def _requests(session: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in session.execute(sa.select(WATCHLIST_SCORE_REQUESTS)).mappings()]


# ---- #3 and M11: the route records, the worker's boundary scores -----------------------------


def test_evaluate_now_reaches_the_worker_and_stores_one_ad_hoc_row_per_concept(
    world: World, monkeypatch, pinned_setup
) -> None:
    """End to end with no double on the wiring: POST /evaluate (the API's real route) records the
    request; the worker's real boundary (the scorer ``attach`` set, the consumer it wired)
    scores it once, out of cadence; GET /watchlist-scores shows it marked."""
    from providers import registry
    from providers.fakes import FakeModelHandle
    from training.tasks import run_log_root

    assert scenario.evaluated(world, monkeypatch).status_code == 200
    run_id = "run-scored"
    log_path = run_log.run_log_path(run_log_root(None), run_id)
    with world.session() as worker:
        ctx = boundary_context(
            run_id=run_id,
            session=worker,
            log_path=log_path,
            take_step=FakeStep(),
            evaluate=FakeEvaluate(),
            emit=FakeEmit(),
            test_every=1000,
            retention_every=1000,
        )
        scorer = wiring.attach(
            ctx,
            pinned_setup,
            module=wf.tiny_model(),
            tokenizer=wf.CharTokenizer(),
            record=_Record(),
            run_id=run_id,
            log_path=log_path,
            session=worker,
            start_step=0,
        )
        worker.commit()
        assert scorer is not None

        registry.bind_model_handle(FakeModelHandle(answers="a long enough answer"))
        try:
            responses = [
                world.client.post(f"/api/v1/runs/{run_id}/evaluate", json={"kinds": ["test"]})
                for _ in range(2)
            ]
        finally:
            registry.bind_model_handle(None)
        for response in responses:
            assert response.status_code == 200, response.text
            answer = response.json()["watchlist"]
            assert answer["status"] == "pending" and answer["scored"] is False
            assert answer["requested_at"] and answer["refused"] is None
        assert [(r["run_id"], r["request_count"]) for r in _requests(worker)] == [(run_id, 2)]

        before = scorer.calls
        outcome = run_boundary(ctx, step=5, round_number=0)
        run_boundary(ctx, step=6, round_number=0)
        worker.commit()
        assert scorer.calls - before == 1, "two requests collapse into one score, served once"
        assert "watchlist_ad_hoc" in outcome.effects and "watchlist" not in outcome.effects
        rows = [dict(r) for r in worker.execute(sa.select(WATCHLIST_SCORES)).mappings()]
        ad_hoc = [r for r in rows if r["out_of_cadence"]]
        assert sorted((r["step"], r["concept_index"]) for r in ad_hoc) == [(5, 0), (5, 1)]
        assert _requests(worker) == []

    body = world.client.get(f"/api/v1/runs/{run_id}/watchlist-scores").json()
    points = [p for c in body["concepts"] for p in c["points"] if p["out_of_cadence"]]
    assert [p["step"] for p in points] == [5, 5]


# ---- #2 and M10: drive_run's acquisition and its request at run end --------------------------


class _Release:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1


def test_a_changed_watchlist_on_continue_releases_the_acquisition_once(
    rig, monkeypatch, pinned_setup, tmp_path
) -> None:
    """#2: ``attach`` refuses a continue whose lens changed; the acquisition is released exactly
    once (it raised before the loop's ``try``)."""
    from tests.integration.test_in_process_provider_wiring import RUN

    log_path = run_log.run_log_path(tasks.run_log_root(rig["log_root"].parent), RUN)
    first = {
        **pinned_setup.pinned.record(),
        "acquired_identity": hook.identity_of(_Record(), None),
        "acquired_at_step": 0,
    }
    run_log.append(log_path, hook.pin_block(RUN, 0, first))
    raw = wf.lens_bytes(wf.lens_tensors(seed=5))
    changed = wf.Source(wf.handoff(hashlib.sha256(raw).hexdigest()), raw)
    moved = wiring.WatchlistSetup(
        sample=pinned_setup.sample,
        every=1,
        pinned=watchlist_source.pin(wf.block(), transport=changed.transport()),
        prompts=list(wf.PROMPTS),
    )
    release = _Release()
    monkeypatch.setattr(
        tasks,
        "acquire_for_run",
        lambda spec: AcquiredModel(Model(), wf.CharTokenizer(), RECORD, release=release),
    )
    monkeypatch.setattr(tasks, "verify_checkpoint_source", lambda *a, **k: None)
    with pytest.raises(Refusal) as caught:
        drive_run(rig, watchlist=moved, start_step=3, max_steps=4, evaluate_step_zero=False)
    assert caught.value.code == "watchlist_changed_since_start"
    assert release.calls == 1


def test_a_request_no_boundary_served_is_cleared_at_run_end(rig) -> None:
    """M10 (success): the run's ad-hoc request does not outlive drive_run, so a later continue
    does not score a stale request as if it had just been made."""
    from tests.integration.test_in_process_provider_wiring import RUN
    from tests.support.jobs import session_for

    with session_for(rig["engine"]) as session:
        wiring.request_score(session, RUN)
        session.commit()
    with session_for(rig["engine"]) as session:
        tasks.drive_run(**_drive_kwargs(rig), session=session)
        session.commit()
    with session_for(rig["engine"]) as session:
        assert _requests(session) == []


def test_a_failed_run_clears_its_request_in_the_committed_half(rig) -> None:
    """M10 (failure): drive_run raises; the run driver's failure path rolls back and marks the
    run failed. The clearing must survive that rollback."""
    from tests.integration.test_in_process_provider_wiring import RUN
    from tests.support.jobs import session_for
    from training import run_driver

    def observer(step: int) -> None:
        raise RuntimeError("the evaluation failed")

    with session_for(rig["engine"]) as session:
        wiring.request_score(session, RUN)
        session.commit()
    with session_for(rig["engine"]) as session:
        with pytest.raises(RuntimeError):
            tasks.drive_run(**_drive_kwargs(rig), session=session, evaluate=observer)
        run_driver._finalize_failed(
            session, RUN, code="run_loop_error", message="x", emit=None, log_root=rig["log_root"]
        )
    with session_for(rig["engine"]) as session:
        assert _requests(session) == []


def _drive_kwargs(rig) -> dict[str, Any]:
    from pathlib import Path as _Path

    from tests.integration.test_in_process_provider_wiring import CFG, RUN, Objective
    from tests.integration.test_in_process_provider_wiring import Registry as _Registry
    from tests.integration.test_in_process_provider_wiring import Source as _Source
    from training.acquisition.base import AcquisitionSpec

    return {
        "run_id": RUN,
        "spec": AcquisitionSpec(path=_Path("/data/checkpoints/base")),
        "cfg": CFG,
        "batch_source": _Source(),
        "objectives": _Registry(Objective()),
        "log_root": rig["log_root"].parent,
        "trainer_state_root": rig["states"],
        "max_steps": 1,
        "evaluate_step_zero": True,
    }


# ---- #7: the concept is re-checked when the run pins -----------------------------------------


def _definition(concept: Any) -> Any:
    return SimpleNamespace(
        watchlist=wf.block(),
        cadences=SimpleNamespace(test_every=1, retention_every=1),
        enabled_conditions=lambda: {
            "watchlist_limit": {
                "concept": concept,
                "bound": 0.0,
                "direction": "above",
                "consecutive_boundaries": 1,
            }
        },
    )


def test_prepare_refuses_a_concept_the_pinned_watchlist_does_not_hold(monkeypatch) -> None:
    monkeypatch.setenv("ACTIVATION_SOURCE_BASE_URL", "http://source.invalid:9000")
    reset_scoring_settings()
    source = wf.served()
    prompts_read: list[Any] = []
    monkeypatch.setattr(watchlist_run, "sample_prompts", lambda *a: prompts_read.append(a) or [])
    try:
        with pytest.raises(Refusal) as caught:
            watchlist_run.prepare(
                _definition(" nowhere"), session=None, transport=source.transport()
            )
        assert caught.value.code == "watchlist_concept_unknown"
        assert prompts_read == [], "refused before the sample is read, before step 1"
        tokens = [c["token"] for c in source.document["watchlists"][0]["scoring"]["concepts"]]
        ok = watchlist_run.prepare(
            _definition(tokens[0]), session=None, transport=source.transport()
        )
        assert ok is not None and ok.pinned is not None
    finally:
        reset_scoring_settings()


# ---- #9: a resumed run's freshness counts from its first pin ---------------------------------


def test_a_resume_carries_the_first_acquisition_and_its_step(pinned_setup, tmp_path: Path) -> None:
    log_path = tmp_path / "run.jsonl"
    first_identity = {**hook.identity_of(_Record(), None), "repo_id": "example-org/first"}
    run_log.append(
        log_path,
        hook.pin_block(
            "run-r",
            0,
            {
                **pinned_setup.pinned.record(),
                "acquired_identity": first_identity,
                "acquired_at_step": 0,
            },
        ),
    )

    class _Checkpoint:  # the resumed acquisition: a checkpoint, not the first weights
        source_kind = "local_dir"
        source_repo = "local/checkpoint-step-4"
        base_model = "local/checkpoint-step-4"
        source_revision_resolved = None

    ctx = boundary_context(log_path=log_path)
    scorer = wiring.attach(
        ctx,
        pinned_setup,
        module=wf.tiny_model(),
        tokenizer=wf.CharTokenizer(),
        record=_Checkpoint(),
        run_id="run-r",
        log_path=log_path,
        session=None,
        start_step=4,
    )
    assert scorer is not None
    assert scorer.base_identity == first_identity and scorer.start_step == 0
    assert scorer.current_identity(6)["commits_since_load"] == 6
    block = scorer(6)
    assert block["current_identity"]["repo_id"] == "example-org/first"
    assert block["current_identity"]["commits_since_load"] == 6
    pins = [b["pin"] for b in run_log.read_blocks(log_path, block="watchlist") if b["pin"]]
    assert pins[-1]["acquired_identity"] == first_identity and pins[-1]["acquired_at_step"] == 0


def test_an_attached_continue_records_not_resident_even_when_the_watchlist_changed(
    pinned_setup, tmp_path: Path
) -> None:
    """#2: the not-resident check comes before the continue check. A run whose weights are not
    here scores nothing, so a changed watchlist cannot split its curve; it trains on."""
    log_path = tmp_path / "run.jsonl"
    first = {
        **pinned_setup.pinned.record(),
        "watchlist_sha256": "0" * 64,
        "acquired_identity": hook.identity_of(_Record(), None),
        "acquired_at_step": 0,
    }
    run_log.append(log_path, hook.pin_block("run-a", 0, first))
    ctx = boundary_context(log_path=log_path)
    scorer = wiring.attach(
        ctx,
        pinned_setup,
        module=None,
        tokenizer=None,
        record=_Record(),
        run_id="run-a",
        log_path=log_path,
        session=None,
        start_step=3,
    )
    assert scorer is None and ctx.score_watchlist is None
    blocks = list(run_log.read_blocks(log_path, block="watchlist"))
    assert blocks[-1]["refused"]["code"] == "watchlist_model_not_resident"
