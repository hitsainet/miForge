"""An evaluation's practice measure falls back to the CPU, and a requested evaluation's refusal is
kept and reported (2026-12-28, live candidate ``wspc_4f9798169e85``).

Live: the ``wsp-evaluate-requested`` beat evaluated an MLP candidate after its replay; miServer had
18.5 GB on the only 24 GB card, the card's plan refused ``wsp_measure_device_memory_insufficient``
and the WHOLE evaluation was refused. The beat had already deleted the request, so the refusal
reached only a log line and the caller read "no verdict" for ever.

* D33: the measure runs on the card when it fits, else on the CPU; a card that cannot be resolved
  or cannot hold the measure sends the whole measure to the CPU (the card released, the measure
  started over: never two devices in one evaluation), and the verdict's
  ``control_selection.measure_device`` (a re-score's job ``measure_device``) records the CPU. A
  card held by a training run still refuses ``wsp_measure_gpu_busy`` (``test_evaluate_gpu.py``).
* The sweep keeps the request row: a transient refusal is retried after ``REQUEST_RETRY_S`` at most
  ``REQUEST_MAX_ATTEMPTS`` times; a terminal one is recorded; ``GET /wsp/candidates/{id}`` and the
  verdict read's 404 report it; the caller's next evaluate starts over.
"""

from __future__ import annotations

import datetime as dt
import weakref
from typing import Any, ClassVar

import httpx
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import refuse
from tests.integration.wsp.test_evaluate import Ev, _client, ev, scorer
from tests.integration.wsp.test_evaluate_gpu import _hold, _settings
from tests.integration.wsp.test_rescore_jobs import CARD, _execute, _leases, sent
from wsp import evaluate, rescore_jobs
from wsp.models import WspEvaluateRequest
from wsp.practice_device import DevicePractice as _RealDevicePractice
from wsp.settings import get_wsp_settings

__all__ = ["ev", "sent"]

CPU_RECORD = {"kind": "cpu", "gpu_uuid": None, "name": None}


class _TightCard:
    """``DevicePractice`` on torch's CPU device standing in for a card too full for even one
    practice row: its plan refuses ``wsp_measure_device_memory_insufficient``, as the live 24 GB
    card did with miServer's 18.5 GB model on it."""

    made: ClassVar[list[Any]] = []
    passes: ClassVar[list[int]] = []
    #: A weak reference to each card measure made, to see when it is no longer held.
    alive: ClassVar[list[Any]] = []

    def __new__(cls, function: Any, activations: Any, offsets: Any, device: Any) -> Any:
        import weakref

        import torch

        from wsp.practice_device import MeasureDevice

        cls.made.append(device)
        # A fallback that asks for the card again would never end: fail it instead.
        assert len(cls.made) < 5, "the measure went back to the card it had left"
        inner = _RealDevicePractice(
            function,
            activations,
            offsets,
            MeasureDevice("cpu-torch"),
            torch_device=torch.device("cpu"),
            budget_bytes=1,
        )
        real = inner.scores

        def scores(heads: Any, **kwargs: Any) -> Any:
            cls.passes.append(len(heads))
            return real(heads, **kwargs)

        inner.scores = scores  # type: ignore[method-assign]
        cls.alive.append(weakref.ref(inner))
        return inner


@pytest.fixture
def numpy_rows(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Every head the numpy evaluator scores in a practice measure (the CPU path)."""
    from wsp.weight_ops import evaluator

    seen: list[int] = []
    real = evaluator.score_rows

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(evaluator, "score_rows", spy)
    return seen


def _tight(monkeypatch: pytest.MonkeyPatch) -> type[_TightCard]:
    from wsp import practice_device

    _TightCard.made, _TightCard.passes, _TightCard.alive = [], [], []
    device = practice_device.MeasureDevice("cuda", CARD, "Test card", 0)
    monkeypatch.setattr(practice_device, "select", lambda request: device)
    monkeypatch.setattr(practice_device, "DevicePractice", _TightCard)
    return _TightCard


def _no_leases(ev: Ev) -> None:
    with ev.world.engine.begin() as conn:
        conn.execute(sa.text("DELETE FROM mf_leases"))


def _measure_device(document: dict[str, Any]) -> Any:
    return document["control_selection"]["measure_device"]


# ------------------------------------------------------------------------ the CPU fallback (D33)


def test_a_card_too_small_evaluates_on_the_cpu_and_records_it(
    ev: Ev, monkeypatch: pytest.MonkeyPatch, numpy_rows: list[int]
) -> None:
    cid, sha = ev.candidate()
    _no_leases(ev)
    card = _tight(monkeypatch)
    numpy_rows.clear()
    fake = scorer(ev)
    with Session(ev.world.engine) as session:
        document = evaluate.evaluate(
            session, cid, sha, settings=_settings(), transport=fake.transport()
        )
        session.commit()
    assert document["value"] and fake.calls >= 1 and ev.verdicts() == 1
    # The card was chosen and tried once; its first pass refused before scoring a row, so every
    # head of the measure was scored on the CPU (one device for the whole evaluation).
    assert len(card.made) == 1 and card.made[0].gpu_uuid == CARD and len(card.passes) == 1
    assert numpy_rows, "the CPU never measured"
    assert _measure_device(document) == CPU_RECORD
    # The card's lease was taken for the evaluation and released before the CPU measure.
    assert _leases(ev) == [(CARD, f"wspev_{cid}", False)]


def test_the_route_answers_the_cpu_verdict_when_the_card_is_too_small(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    cid, sha = ev.candidate()
    _no_leases(ev)
    _tight(monkeypatch)
    fake = scorer(ev)
    with fake.serve() as url:
        monkeypatch.setenv("MIWORKBENCH_API_URL", url)
        get_wsp_settings.cache_clear()
        client, _ = _client(ev)
        answer = client.post(f"/api/v1/wsp/candidates/{cid}/evaluate", json={"request_sha256": sha})
    assert answer.status_code == 200, answer.text
    assert _measure_device(answer.json()) == CPU_RECORD


def test_no_card_to_resolve_measures_on_the_cpu_without_a_lease(
    ev: Ev, monkeypatch: pytest.MonkeyPatch, numpy_rows: list[int]
) -> None:
    from wsp import practice_device

    cid, sha = ev.candidate()
    _no_leases(ev)

    def absent(request: Any) -> Any:
        raise refuse("no_cuda_device_visible", "torch sees CUDA but nvidia-smi lists no device.")

    monkeypatch.setattr(practice_device, "select", absent)
    numpy_rows.clear()
    fake = scorer(ev)
    with Session(ev.world.engine) as session:
        document = evaluate.evaluate(
            session, cid, sha, settings=_settings(), transport=fake.transport()
        )
        session.commit()
    assert _measure_device(document) == CPU_RECORD and numpy_rows
    assert _leases(ev) == []


def test_a_rescore_whose_card_is_too_small_runs_on_the_cpu_and_the_job_records_it(
    ev: Ev, sent: list[Any], monkeypatch: pytest.MonkeyPatch, numpy_rows: list[int]
) -> None:
    cid, _ = ev.candidate()
    _no_leases(ev)
    card = _tight(monkeypatch)
    numpy_rows.clear()
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    phases: list[str] = []
    real_update = rescore_jobs._update

    def spy(factory: Any, job_id: str, **values: Any) -> None:
        if "phase" in values:
            phases.append(str(values["phase"]))
        real_update(factory, job_id, **values)

    monkeypatch.setattr(rescore_jobs, "_update", spy)
    assert _execute(ev, job["job_id"], fake)["outcome"] == "done"
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "done" and got["measure_device"] == CPU_RECORD
    assert len(card.made) == 1 and len(card.passes) == 1 and numpy_rows
    assert any("could not hold" in p and "memory_insufficient" in p for p in phases), phases
    verdict = client.get(f"/api/v1/wsp/candidates/{cid}/rescores").json()
    assert _measure_device(verdict["items"][0]) == CPU_RECORD
    assert _leases(ev) == [(CARD, job["job_id"], False)]


# ------------------------------------------ a barrier is never measured on the CPU (2027-01-01)


def _card_only(ev: Ev, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every kind this file's bundles have counts as card-only, as ``barrier_probe`` really does."""
    assert evaluate.CARD_ONLY_KINDS == {"barrier_probe"}
    with ev.world.engine.connect() as conn:
        kinds = conn.execute(sa.text("SELECT DISTINCT bundle_kind FROM mf_wsp_bundles")).scalars()
        monkeypatch.setattr(evaluate, "CARD_ONLY_KINDS", frozenset(kinds))


def test_a_barrier_a_full_card_cannot_hold_waits_and_never_runs_on_the_cpu(
    ev: Ev, monkeypatch: pytest.MonkeyPatch, numpy_rows: list[int]
) -> None:
    cid, sha = ev.candidate()
    _no_leases(ev)
    _request(ev, cid, sha)
    card = _tight(monkeypatch)
    _card_only(ev, monkeypatch)
    numpy_rows.clear()
    assert _sweep(ev, dt.datetime.now(dt.UTC)) == {cid: f"retry:{evaluate.MEASURE_GPU_BUSY}"}
    assert len(card.made) == 1 and not numpy_rows and ev.verdicts() == 0
    assert all(ref() is None for ref in card.alive), "the refusal kept the card's tensors"
    assert _leases(ev) == [(CARD, f"wspev_{cid}", False)]
    client, _ = _client(ev)
    request = client.get(f"/api/v1/wsp/candidates/{cid}").json()["evaluate_request"]
    assert request["state"] == "waiting" and "Test card" in request["last_message"]
    assert "unload the model" in request["last_message"]


def test_a_barrier_rescore_on_a_full_card_fails_at_once_and_names_it(
    ev: Ev, sent: list[Any], monkeypatch: pytest.MonkeyPatch, numpy_rows: list[int]
) -> None:
    cid, _ = ev.candidate()
    _no_leases(ev)
    _tight(monkeypatch)
    _card_only(ev, monkeypatch)
    numpy_rows.clear()
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    done = _execute(ev, job["job_id"], scorer(ev))
    assert done["outcome"] == "failed" and done["error_code"] == rescore_jobs.GPU_BUSY
    assert not numpy_rows and _leases(ev) == [(CARD, job["job_id"], False)]


# --------------------------------------------------- a requested evaluation's refusal is visible


def _request(ev: Ev, cid: str, sha: str, **values: Any) -> None:
    with Session(ev.world.engine) as session:
        session.add(
            WspEvaluateRequest(
                candidate_id=cid,
                request_sha256=sha,
                requested_at=dt.datetime.now(dt.UTC),
                **values,
            )
        )
        session.commit()


def _sweep(ev: Ev, at: dt.datetime) -> dict[str, str]:
    fake = scorer(ev)
    with Session(ev.world.engine) as session:
        return evaluate.run_requested(
            session, settings=_settings(), transport=fake.transport(), now=at
        )


def test_a_terminal_refusal_is_recorded_and_both_reads_report_it(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    cid, sha = ev.candidate()
    _request(ev, cid, sha)

    def refused(*args: Any, **kwargs: Any) -> Any:
        raise refuse("wsp_change_limit_exceeded", "The patch breaks its run's change limits.")

    with monkeypatch.context() as mp:
        mp.setattr(evaluate, "material", refused)
        now = dt.datetime.now(dt.UTC)
        assert _sweep(ev, now) == {cid: "refused:wsp_change_limit_exceeded"}
        # Terminal: never swept again, however late.
        assert _sweep(ev, now + dt.timedelta(days=30)) == {}
    client, _ = _client(ev)
    read = client.get(f"/api/v1/wsp/candidates/{cid}").json()
    request = read["evaluate_request"]
    assert read["verdict"] is None and request["state"] == "refused"
    assert request["last_code"] == "wsp_change_limit_exceeded" and request["attempts"] == 1
    assert "change limits" in request["last_message"] and request["next_attempt_at"] is None
    listed = client.get("/api/v1/wsp/candidates").json()["candidates"]
    assert [c["evaluate_request"]["state"] for c in listed if c["candidate_id"] == cid] == [
        "refused"
    ]
    missing = client.get(f"/api/v1/wsp/candidates/{cid}/verdict")
    assert missing.status_code == 404
    error = missing.json()["error"]
    assert error["code"] == "wsp_verdict_not_found"
    assert "wsp_change_limit_exceeded" in error["message"]
    # Terminal: the message says to start over, not to wait.
    assert "evaluate again" in error["message"] and "read it again later" not in error["message"]
    assert error["details"]["evaluate_request"]["state"] == "refused"
    # The caller's next evaluate starts over: here it scores, and the refusal is cleared.
    with Session(ev.world.engine) as session:
        evaluate.evaluate(session, cid, sha, settings=_settings(), transport=scorer(ev).transport())
        session.commit()
    assert ev.verdicts() == 1
    assert client.get(f"/api/v1/wsp/candidates/{cid}").json()["evaluate_request"] is None


def test_a_transient_refusal_is_retried_at_most_the_cap(ev: Ev) -> None:
    cid, sha = ev.candidate()
    _no_leases(ev)
    _request(ev, cid, sha)
    _hold(ev)  # a training run holds the card for the whole test: busy every time
    from wsp import practice_device

    with pytest.MonkeyPatch.context() as mp:
        device = practice_device.MeasureDevice("cuda", CARD, "Test card", 0)
        mp.setattr(practice_device, "select", lambda request: device)
        now = dt.datetime.now(dt.UTC)
        step = dt.timedelta(seconds=evaluate.REQUEST_RETRY_S)
        busy = evaluate.MEASURE_GPU_BUSY
        outcomes = []
        client, _ = _client(ev)
        for attempt in range(evaluate.REQUEST_MAX_ATTEMPTS):
            at = now + attempt * step
            outcomes.append(_sweep(ev, at)[cid])
            if attempt == 0:
                # Waiting, and the reads already say why: the refusal is recorded at once.
                first = client.get(f"/api/v1/wsp/candidates/{cid}").json()["evaluate_request"]
                assert first["state"] == "waiting" and first["attempts"] == 1
                assert first["last_code"] == busy and "run_training" in first["last_message"]
                assert first["next_attempt_at"] is not None
            # Not due again before the back-off has passed.
            assert _sweep(ev, at + step / 2) == {}
        assert outcomes == [f"retry:{busy}"] * (evaluate.REQUEST_MAX_ATTEMPTS - 1) + [
            f"refused:{busy}"
        ]
        assert _sweep(ev, now + 100 * step) == {}
    request = client.get(f"/api/v1/wsp/candidates/{cid}").json()["evaluate_request"]
    assert request["state"] == "refused" and request["last_code"] == busy
    assert request["attempts"] == evaluate.REQUEST_MAX_ATTEMPTS == request["max_attempts"]
    assert ev.verdicts() == 0


def test_a_retry_waiting_is_reported_with_its_next_try(ev: Ev) -> None:
    cid, sha = ev.candidate()
    now = dt.datetime.now(dt.UTC)
    _request(
        ev,
        cid,
        sha,
        attempts=1,
        last_code=evaluate.MEASURE_GPU_BUSY,
        last_message="busy",
        last_attempt_at=now,
        next_attempt_at=now + dt.timedelta(hours=1),
    )
    client, _ = _client(ev)
    request = client.get(f"/api/v1/wsp/candidates/{cid}").json()["evaluate_request"]
    assert request["state"] == "waiting" and request["next_attempt_at"] is not None
    error = client.get(f"/api/v1/wsp/candidates/{cid}/verdict").json()["error"]
    assert "1 of" in error["message"] and evaluate.MEASURE_GPU_BUSY in error["message"]


def test_a_worker_killed_every_attempt_is_refused_not_looped(ev: Ev) -> None:
    cid, sha = ev.candidate()
    now = dt.datetime.now(dt.UTC)
    # Every attempt was taken (claimed) and none recorded an outcome; the last claim has lapsed.
    _request(
        ev,
        cid,
        sha,
        attempts=evaluate.REQUEST_MAX_ATTEMPTS,
        last_attempt_at=now - dt.timedelta(days=1),
        next_attempt_at=now - dt.timedelta(seconds=1),
    )
    assert _sweep(ev, now) == {cid: f"refused:{evaluate.REQUEST_INTERRUPTED}"}
    assert ev.verdicts() == 0 and _sweep(ev, now + dt.timedelta(days=1)) == {}


def test_a_taken_request_is_left_alone_while_its_claim_runs(ev: Ev) -> None:
    cid, sha = ev.candidate()
    now = dt.datetime.now(dt.UTC)
    _request(ev, cid, sha, attempts=1, last_attempt_at=now, next_attempt_at=now + dt.timedelta(1))
    assert _sweep(ev, now) == {} and ev.verdicts() == 0


def test_the_sweep_takes_the_row_before_evaluating(ev: Ev, monkeypatch: pytest.MonkeyPatch) -> None:
    """The attempt is counted and the claim written, committed, before the evaluation starts: a
    worker killed inside it leaves a counted, claimed row (never an endless loop)."""
    cid, sha = ev.candidate()
    _request(ev, cid, sha)
    seen: list[tuple[Any, ...]] = []

    def killed(*args: Any, **kwargs: Any) -> Any:
        with ev.world.engine.connect() as conn:
            seen.append(
                tuple(
                    conn.execute(
                        sa.text(
                            "SELECT state, attempts, next_attempt_at IS NOT NULL "
                            "FROM mf_wsp_evaluate_requests WHERE candidate_id = :c"
                        ),
                        {"c": cid},
                    ).one()
                )
            )
        raise RuntimeError("worker killed")

    monkeypatch.setattr(evaluate, "evaluate", killed)
    now = dt.datetime.now(dt.UTC)
    assert _sweep(ev, now) == {cid: "error:RuntimeError"}
    assert seen == [("waiting", 1, True)]


def test_a_successful_sweep_clears_the_request(ev: Ev) -> None:
    cid, sha = ev.candidate()
    _request(ev, cid, sha)
    assert _sweep(ev, dt.datetime.now(dt.UTC)) == {cid: "evaluated"}
    client, _ = _client(ev)
    read = client.get(f"/api/v1/wsp/candidates/{cid}").json()
    assert read["evaluate_request"] is None and read["verdict"] is not None


def test_a_new_evaluate_starts_a_refused_request_over(ev: Ev) -> None:
    """The caller's next evaluate, refused again for a pending replay, resets the recorded
    refusal: the request waits afresh, with no attempt and no refusal."""
    from tests.integration.wsp.test_reproduce import ON, _replayable, _run_of

    cid, sha = ev.candidate()
    _replayable(ev, _run_of(ev, cid))
    _request(
        ev,
        cid,
        sha,
        state="refused",
        attempts=evaluate.REQUEST_MAX_ATTEMPTS,
        last_code=evaluate.MEASURE_GPU_BUSY,
        last_message="busy",
        last_attempt_at=dt.datetime.now(dt.UTC),
    )
    with pytest.raises(Exception) as caught:
        ev.evaluate(cid, sha, scorer(ev), **ON)
    assert getattr(caught.value, "code", None) == "wsp_candidate_reproduction_pending"
    client, _ = _client(ev)
    request = client.get(f"/api/v1/wsp/candidates/{cid}").json()["evaluate_request"]
    assert request["state"] == "waiting" and request["attempts"] == 0
    assert request["last_code"] is None and request["next_attempt_at"] is None


# ---------------------------------------- an unmeasured verdict stores and reads (2026-12-28)


def test_an_incomplete_sets_evaluation_stores_a_valid_unmeasured_verdict(ev: Ev) -> None:
    """Live 2026-12-28: the scorer answered no false-alarm set; the verdict is ``unmeasured``,
    computes no retention, and its ``retention: {}`` failed the run contract, so evaluate 422'd
    and the verdict was lost. It now stores, validates and reads."""
    from wsp.schemas import validate_run

    cid, sha = ev.candidate()

    def no_false_alarm_sets(answer: dict[str, Any]) -> None:
        answer["sets"] = [
            s for s in answer["sets"] if s["role"] not in ("everyday_text", "nonsense_text")
        ]

    fake = scorer(ev, tamper=no_false_alarm_sets, validate_answer=False)
    with Session(ev.world.engine) as session:
        document = evaluate.evaluate(
            session, cid, sha, settings=_settings(), transport=fake.transport()
        )
        session.commit()
    assert document["value"] == "unmeasured"
    assert any(r.startswith("heldout_set_missing:") for r in document["reasons"])
    assert "retention" not in document
    for block in ("sensitivity_grid", "twin", "guards", "min_gain_pp"):
        assert block in document, block
    client, _ = _client(ev)
    got = client.get(f"/api/v1/wsp/candidates/{cid}/verdict")
    assert got.status_code == 200, got.text
    assert got.json()["value"] == "unmeasured" and ev.verdicts() == 1
    run_doc = client.get(f"/api/v1/wsp/candidates/{cid}/run-document")
    assert run_doc.status_code == 200, run_doc.text
    validate_run(run_doc.json())


# ---------------------------------------- the card's cache goes back after a measure (2026-12-28)


@pytest.fixture
def emptied(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Every ``torch.cuda.empty_cache`` call (live: the API process kept 13,808 MiB cached on
    the one 24 GB card after an evaluation)."""
    import torch

    calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    return calls


def test_an_evaluation_on_the_card_returns_its_cache(
    ev: Ev, emptied: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.integration.wsp.test_rescore_jobs import _CardOnCpu
    from wsp import practice_device

    cid, sha = ev.candidate()
    _no_leases(ev)
    device = practice_device.MeasureDevice("cuda", CARD, "Test card", 0)
    monkeypatch.setattr(practice_device, "select", lambda request: device)
    made: list[Any] = []

    def on_card(*args: Any, **kwargs: Any) -> Any:
        probe = _CardOnCpu(*args, **kwargs)
        made.append(weakref.ref(probe))
        return probe

    monkeypatch.setattr(practice_device, "DevicePractice", on_card)
    order: list[str] = []

    def empty() -> None:
        held = any(ref() is not None for ref in made)
        order.append("empty:held" if held else "empty:free")

    monkeypatch.setattr("torch.cuda.empty_cache", empty)
    answers = scorer(ev).transport()

    def score(request: httpx.Request) -> httpx.Response:
        order.append("score")
        return answers.handle_request(request)

    with Session(ev.world.engine) as session:
        evaluate.evaluate(
            session, cid, sha, settings=_settings(), transport=httpx.MockTransport(score)
        )
        session.commit()
    # 2026-12-31, live (``wspc_89026def39f6``): the measure's 17 GiB stayed cached through the
    # scorer's calls, and miWorkbench ran out of memory on the same card. It goes back once the
    # measure is unreachable and before the first call, then again with the lease.
    assert made and "score" in order
    assert order[: order.index("score")] == ["empty:free"]
    assert order[-1] == "empty:free"


def test_a_refused_card_measure_returns_its_cache_before_the_cpu_measure(
    ev: Ev, emptied: list[int], monkeypatch: pytest.MonkeyPatch, numpy_rows: list[int]
) -> None:
    cid, sha = ev.candidate()
    _no_leases(ev)
    _tight(monkeypatch)
    emptied.clear()
    numpy_rows.clear()
    order: list[str] = []

    def empty() -> None:
        # On a real card a block is returned only once nothing holds its tensor: record whether
        # the refused card measure was still reachable (the refusal's traceback holds it).
        emptied.append(1)
        held = any(ref() is not None for ref in _TightCard.alive)
        order.append("empty:held" if held else "empty:free")

    monkeypatch.setattr("torch.cuda.empty_cache", empty)
    from wsp.weight_ops import evaluator

    real = evaluator.score_rows

    def cpu(*args: Any, **kwargs: Any) -> Any:
        order.append("cpu")
        return real(*args, **kwargs)

    monkeypatch.setattr(evaluator, "score_rows", cpu)
    with Session(ev.world.engine) as session:
        evaluate.evaluate(session, cid, sha, settings=_settings(), transport=scorer(ev).transport())
        session.commit()
    # The cache is returned once the card measure is unreachable, before any CPU work.
    first_cpu = order.index("cpu")
    assert "empty:free" in order[:first_cpu], order[: first_cpu + 1]


@pytest.mark.parametrize("tight", [False, True], ids=["measured", "fell_back"])
def test_a_rescore_on_the_card_returns_its_cache(
    ev: Ev, sent: list[Any], emptied: list[int], monkeypatch: pytest.MonkeyPatch, tight: bool
) -> None:
    from tests.integration.wsp.test_rescore_jobs import _CardOnCpu
    from wsp import practice_device

    cid, _ = ev.candidate()
    _no_leases(ev)
    if tight:
        _tight(monkeypatch)
    else:
        device = practice_device.MeasureDevice("cuda", CARD, "Test card", 0)
        monkeypatch.setattr(practice_device, "select", lambda request: device)
        monkeypatch.setattr(practice_device, "DevicePractice", _CardOnCpu)
    fake = scorer(ev)
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    emptied.clear()
    held: list[bool] = []

    def empty() -> None:
        emptied.append(1)
        held.append(any(ref() is not None for ref in _TightCard.alive))

    monkeypatch.setattr("torch.cuda.empty_cache", empty)
    assert _execute(ev, job["job_id"], fake)["outcome"] == "done"
    # Before the scorer's calls (not on the CPU, which cached nothing) and with the lease.
    assert emptied == ([1] if tight else [1, 1])
    if tight:  # the refused card measure was unreachable when its cache was returned
        assert held == [False]


def test_an_opportunistic_card_measure_returns_its_cache(
    ev: Ev, emptied: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``try_card`` (the run's practice check, a bundle's parity check) gives the cache back
    too, whatever the block did."""
    from wsp import practice_device

    device = practice_device.MeasureDevice("cuda", CARD, "Test card", 0)
    monkeypatch.setattr(practice_device, "select", lambda request: device)
    _no_leases(ev)
    emptied.clear()
    with practice_device.try_card(ev.world.engine, "first", "check") as got:
        assert got.kind == "cuda"
    assert emptied == [1]
    with (
        pytest.raises(RuntimeError),
        practice_device.try_card(ev.world.engine, "first", "check2"),
    ):
        raise RuntimeError("the measure failed")
    assert emptied == [1, 1]


@pytest.mark.parametrize(
    ("kind", "warned"),
    [
        ("linear_probe", True),
        ("mlp_probe", True),
        ("barrier_probe", False),
        ("jlens_layers", False),
    ],
)
def test_only_a_classifier_bundle_is_warned_of_an_unmeasured_verdict(
    kind: str, warned: bool
) -> None:
    """A barrier verdict needs no false-alarm set and a J-Lens verdict is judged on fidelity:
    neither is warned; the classifier kinds are."""
    from wsp.runs import VERDICT_WILL_BE_UNMEASURED, unmeasurable_verdict_warnings

    manifest = {"heldout_ref": {"sets": [{"name": "eval", "role": "eval"}]}}
    got = unmeasurable_verdict_warnings(kind, manifest, {"kind": "repair"})
    assert [w["code"] for w in got] == ([VERDICT_WILL_BE_UNMEASURED] if warned else [])


# ---------------------------------------- survivors of the 034 second round (2026-12-30)


def test_a_busy_scorer_leaves_the_request_waiting(ev: Ev) -> None:
    """``wsp_scorer_busy`` is transient: miWorkbench is scoring something else, so the sweep
    tries again after the back-off instead of ending the request."""
    cid, sha = ev.candidate()
    _request(ev, cid, sha)
    busy = scorer(ev, refusal=("scorer_busy", {}))
    now = dt.datetime.now(dt.UTC)
    with Session(ev.world.engine) as session:
        assert evaluate.run_requested(
            session, settings=_settings(), transport=busy.transport(), now=now
        ) == {cid: "retry:wsp_scorer_busy"}
    later = now + dt.timedelta(seconds=evaluate.REQUEST_RETRY_S)
    assert _sweep(ev, later) == {cid: "evaluated"} and ev.verdicts() == 1


def test_an_evaluation_that_crashes_is_recorded_not_left_claimed(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception that is no refusal ends the request and is reported; unrecorded, the row
    would read ``waiting`` under its claim for twelve hours and then crash again."""
    cid, sha = ev.candidate()
    _request(ev, cid, sha)

    def crash(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the disk went away")

    monkeypatch.setattr(evaluate, "material", crash)
    assert _sweep(ev, dt.datetime.now(dt.UTC)) == {cid: "error:RuntimeError"}
    client, _ = _client(ev)
    request = client.get(f"/api/v1/wsp/candidates/{cid}").json()["evaluate_request"]
    assert (request["state"], request["last_code"]) == ("refused", "wsp_evaluate_failed")
    assert request["last_message"] == "RuntimeError: the disk went away"


def test_a_request_another_sweep_took_first_is_not_evaluated_twice(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two sweeps read the same due row; the other claims it before this one does. This one's
    claim matches no row, so it leaves the candidate alone."""
    from wsp import reproduce

    cid, sha = ev.candidate()
    _request(ev, cid, sha)
    now = dt.datetime.now(dt.UTC)
    real = reproduce.state

    def claimed_meanwhile(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        with Session(ev.world.engine) as other:
            row = other.get(WspEvaluateRequest, cid)
            assert row is not None
            row.attempts, row.next_attempt_at = 1, now + dt.timedelta(hours=12)
            other.commit()
        return found

    monkeypatch.setattr(reproduce, "state", claimed_meanwhile)
    assert _sweep(ev, now) == {cid: "taken"}
    assert ev.verdicts() == 0
    with Session(ev.world.engine) as session:
        left = session.get(WspEvaluateRequest, cid)
        assert left is not None and left.attempts == 1  # the other sweep's, not counted again


def test_only_a_card_that_cannot_hold_the_measure_sends_it_to_the_cpu() -> None:
    """Out of memory in the pass itself is a full card, as the plan's refusal is; a card another
    run holds is not (that evaluation is refused, retryable), nor is any other error."""
    from wsp.practice_device import card_cannot_hold

    assert card_cannot_hold(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")) == (
        "cuda_out_of_memory"
    )
    assert card_cannot_hold(refuse("wsp_measure_device_memory_insufficient", "full")) == (
        "wsp_measure_device_memory_insufficient"
    )
    assert card_cannot_hold(refuse("gpu_lease_held", "a run holds it")) is None
    assert card_cannot_hold(RuntimeError("shape mismatch")) is None


def test_a_rescore_with_no_card_to_resolve_runs_on_the_cpu_without_a_lease(
    ev: Ev, sent: list[Any], monkeypatch: pytest.MonkeyPatch, numpy_rows: list[int]
) -> None:
    from wsp import practice_device

    cid, _ = ev.candidate()
    _no_leases(ev)

    def absent(request: Any) -> Any:
        raise refuse("no_cuda_device_visible", "torch sees CUDA but nvidia-smi lists no device.")

    monkeypatch.setattr(practice_device, "select", absent)
    numpy_rows.clear()
    client, _ = _client(ev)
    job = client.post(f"/api/v1/wsp/candidates/{cid}/rescore", json={"B": 300}).json()
    assert _execute(ev, job["job_id"], scorer(ev))["outcome"] == "done"
    got = client.get(f"/api/v1/wsp/rescore-jobs/{job['job_id']}").json()
    assert got["state"] == "done" and got["measure_device"] == CPU_RECORD
    assert numpy_rows and _leases(ev) == []
