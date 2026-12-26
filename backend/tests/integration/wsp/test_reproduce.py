"""FR-018.29 (WR-53; 018 FTASKS 18.1): an A2 candidate is evaluated only once a replay rebuilt it.

The candidates are ``test_evaluate``'s (the real driver and intake). The root conftest turns the
gate off for the tree; every test here turns it back on (``wsp_evaluate_requires_reproduction``).
"""

# ruff: noqa: F811 - ``ev`` is test_evaluate's fixture, imported and used by name
from __future__ import annotations

import shutil

import numpy as np
import pytest
import sqlalchemy as sa

from core.errors import Refusal
from tests.integration.wsp.test_evaluate import Ev, ev, scorer  # noqa: F401 - the fixture
from wsp import lineage, reproduce
from wsp.settings import get_wsp_settings
from wsp.weight_ops.tensor import from_values

ON = {"wsp_evaluate_requires_reproduction": True}


def _run_of(ev: Ev, cid: str) -> str:
    with ev.world.engine.connect() as conn:
        return str(
            conn.execute(
                sa.text("SELECT run_id FROM mf_wsp_candidates WHERE candidate_id = :c"), {"c": cid}
            ).scalar_one()
        )


def _replayable(ev: Ev, run_id: str) -> None:
    """The fixture's session run has no transcript; an A2 session run always has one."""
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE mf_wsp_runs SET transcript_sha256 = :t WHERE run_id = :r"),
            {"t": "0" * 64, "r": run_id},
        )


def _replays(ev: Ev, run_id: str) -> list[tuple[str, str]]:
    with ev.world.engine.connect() as conn:
        rows = conn.execute(
            sa.text("SELECT run_id, caller FROM mf_wsp_runs WHERE replay_of = :r"), {"r": run_id}
        )
        return [(str(a), str(b)) for a, b in rows]


def _finish_replay(ev: Ev, replay_id: str, *, reproduced: bool, patch: str | None) -> None:
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text(
                "UPDATE mf_wsp_runs SET status = 'completed', outcome = 'no_change', "
                "replay_reproduced = :p, replay_patch_sha256 = :s WHERE run_id = :r"
            ),
            {"p": reproduced, "s": patch, "r": replay_id},
        )


def _refusal(ev: Ev, cid: str, sha: str, **settings: object) -> Refusal:
    with pytest.raises(Refusal) as caught:
        ev.evaluate(cid, sha, scorer(ev), **ON, **settings)
    return caught.value


def test_evaluate_queues_the_replay_itself_and_refuses_pending(ev: Ev) -> None:
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    refused = _refusal(ev, cid, sha)
    assert refused.code == "wsp_candidate_reproduction_pending"
    replays = _replays(ev, run_id)
    assert len(replays) == 1 and replays[0][1] == reproduce.CALLER
    assert refused.details["replay_run_id"] == replays[0][0] and refused.details["queued"] is True
    # A second call names the same replay and queues nothing more.
    again = _refusal(ev, cid, sha)
    assert again.details["replay_run_id"] == replays[0][0] and again.details["queued"] is False
    assert len(_replays(ev, run_id)) == 1
    assert ev.verdicts() == 0


def _sweep(ev: Ev, **settings: object) -> dict[str, str]:
    from wsp import evaluate

    s = get_wsp_settings().model_copy(
        update={"miworkbench_api_url": "http://miworkbench.test", **ON, **settings}
    )
    with ev.world.factory() as session:
        return evaluate.run_requested(session, settings=s, transport=scorer(ev).transport())


def test_one_evaluate_yields_the_verdict_once_its_replay_rebuilds_it(ev: Ev) -> None:
    """Debt 2026-12-23: the evaluate refused for a pending replay is not spent: miForge evaluates
    the candidate itself once the replay settles, with no second evaluate call."""
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    refused = _refusal(ev, cid, sha)
    assert refused.details["evaluates_when_reproduced"] is True
    assert _sweep(ev) == {cid: "pending"} and ev.verdicts() == 0
    [(replay_id, _)] = _replays(ev, run_id)
    _finish_replay(ev, replay_id, reproduced=True, patch=None)
    assert _sweep(ev) == {cid: "evaluated"}
    assert ev.verdicts() == 1
    assert _sweep(ev) == {}  # cleared: evaluated once


def test_a_requested_evaluate_whose_replay_failed_is_dropped_not_looped(ev: Ev) -> None:
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    _refusal(ev, cid, sha)
    [(replay_id, _)] = _replays(ev, run_id)
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE mf_wsp_runs SET status = 'failed' WHERE run_id = :r"), {"r": replay_id}
        )
    assert _sweep(ev) == {cid: "dropped:none"}
    assert _sweep(ev) == {} and ev.verdicts() == 0 and len(_replays(ev, run_id)) == 1


def test_with_queuing_off_it_refuses_and_queues_nothing(ev: Ev) -> None:
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    refused = _refusal(ev, cid, sha, wsp_evaluate_queues_reproduction=False)
    assert refused.code == "wsp_candidate_reproduction_pending"
    assert refused.details["replay_run_id"] is None and _replays(ev, run_id) == []


def test_a_reproduced_candidate_is_evaluated(ev: Ev) -> None:
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    _refusal(ev, cid, sha)
    [(replay_id, _)] = _replays(ev, run_id)
    _finish_replay(ev, replay_id, reproduced=True, patch=None)
    assert ev.evaluate(cid, sha, scorer(ev), **ON)["value"] == "improved"


def test_bytes_that_differ_but_round_equal_reproduce(ev: Ev) -> None:
    """The replay's stored patch is re-applied and compared after rounding (here: the same patch,
    with ``replay_reproduced`` false, so only the rounded comparison can pass it)."""
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    _refusal(ev, cid, sha)
    [(replay_id, _)] = _replays(ev, run_id)
    settings = get_wsp_settings()
    source, target = lineage.patch_dir(settings, run_id), lineage.patch_dir(settings, replay_id)
    target.mkdir(parents=True, exist_ok=True)
    for name in (lineage.STORED_PATCH_JSON, lineage.STORED_PATCH_ARRAYS):
        shutil.copyfile(source / name, target / name)
    _finish_replay(ev, replay_id, reproduced=False, patch="1" * 64)
    assert ev.evaluate(cid, sha, scorer(ev), **ON)["value"] == "improved"


def test_a_replay_that_did_not_rebuild_it_is_refused_not_reproduced(ev: Ev) -> None:
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    _refusal(ev, cid, sha)
    [(replay_id, _)] = _replays(ev, run_id)
    _finish_replay(ev, replay_id, reproduced=False, patch="1" * 64)  # no stored patch to apply
    refused = _refusal(ev, cid, sha)
    assert refused.code == "wsp_candidate_not_reproduced"
    assert ev.verdicts() == 0


def _make_pre_a2(ev: Ev, run_id: str) -> None:
    with ev.world.factory() as session:
        from wsp.models import WspRun

        run = session.get(WspRun, run_id)
        assert run is not None and "fitting" in run.request
        run.request = {k: v for k, v in run.request.items() if k != "fitting"}
        session.commit()


def test_a_pre_a2_candidate_is_gated_and_its_first_evaluate_queues_the_replay(ev: Ev) -> None:
    """Operator decision 2026-12-18 ("auto-queue replay"): a run frozen before A2 (no
    ``fitting``) is not exempt; its first evaluate queues its replay, and it is evaluated once
    the replay rebuilt it."""
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _make_pre_a2(ev, run_id)
    _replayable(ev, run_id)
    refused = _refusal(ev, cid, sha)
    assert refused.code == "wsp_candidate_reproduction_pending" and refused.details["queued"]
    [(replay_id, caller)] = _replays(ev, run_id)
    assert caller == reproduce.CALLER and ev.verdicts() == 0
    _finish_replay(ev, replay_id, reproduced=True, patch=None)
    assert ev.evaluate(cid, sha, scorer(ev), **ON)["value"] == "improved"


@pytest.mark.parametrize("queues", [True, False])
def test_a_candidate_that_cannot_be_replayed_is_refused_not_replayable(
    ev: Ev, queues: bool
) -> None:
    """A pre-A2 run with no stored transcript cannot be replayed: refused with its own code and
    the reason, nothing queued, no verdict, whatever the queuing switch says."""
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _make_pre_a2(ev, run_id)  # the fixture's run has no transcript
    refused = _refusal(ev, cid, sha, wsp_evaluate_queues_reproduction=queues)
    assert refused.code == "wsp_candidate_not_replayable"
    assert refused.details["reason"] == "no_transcript" and refused.details["a2"] is False
    assert _replays(ev, run_id) == [] and ev.verdicts() == 0


def test_a_retired_providers_candidate_is_not_replayable(ev: Ev) -> None:
    cid, sha = ev.candidate()
    run_id = _run_of(ev, cid)
    _replayable(ev, run_id)
    with ev.world.engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE mf_wsp_runs SET provider_id = 'weightspace' WHERE run_id = :r"),
            {"r": run_id},
        )
    refused = _refusal(ev, cid, sha)
    assert refused.code == "wsp_candidate_not_replayable"
    assert refused.details["reason"] == "provider_retired:weightspace"
    assert _replays(ev, run_id) == []


def test_rounding_passes_1e_14_and_not_1e_6() -> None:
    base = np.linspace(-1.0, 1.0, 12).reshape(3, 4)
    one = {"w": from_values("float64", base)}
    assert reproduce.rounded_sha256(one) == reproduce.rounded_sha256(
        {"w": from_values("float64", base + 1e-14)}
    )
    assert reproduce.rounded_sha256(one) != reproduce.rounded_sha256(
        {"w": from_values("float64", base + 1e-6)}
    )
