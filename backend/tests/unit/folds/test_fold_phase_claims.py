"""026 review 2, finding 9: concurrent posts of one equivalence phase are serialised.

Two posts of the same phase that both read the session file before either saved it would both
score, and the later save would overwrite the earlier (the floor would even take both scorings
from one request). The guard is the database's: ``mf_fold_phase_claims``' primary key
``(fold_id, phase, scoring)``, inserted and committed before the server is read.

Each request here runs on its own thread with its own database session, as two API requests do;
the first is held inside its scoring while the second posts the same phase."""

from __future__ import annotations

import threading
from datetime import timedelta
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import Refusal
from services.folds import equivalence
from tests.unit.folds.test_equivalence import (  # noqa: F401 - the fixture
    BASE,
    BASE_LP,
    FID,
    PROMPTS,
    Scripted,
    _score,
    _status,
    _table,
    world,
)
from training.runtypes.tables import FOLD_PHASE_CLAIMS

FIRST = {"prompts": PROMPTS, "dataset_version_id": "dv1"}


class Held(Scripted):
    """Scores like :class:`Scripted`, but the first call waits until released."""

    def __init__(self) -> None:
        super().__init__(_table(_score(BASE_LP)))
        self.entered = threading.Event()
        self.release = threading.Event()

    def score(self, prompts: Any) -> Any:
        if not self.entered.is_set():
            self.entered.set()
            assert self.release.wait(30), "the held scoring was never released"
        return super().score(prompts)


def _post(
    world: Any, scorer: Scripted, session: Any, body: Any = None  # noqa: F811
) -> dict[str, Any]:
    return equivalence.run_phase(
        session,
        FID,
        "floor",
        body,
        root=world["root"],
        status_reader=lambda: _status(BASE, marker="2026-12-19T10:00:00Z"),
        scorer_factory=scorer.factory,
    )


def _claims(world: Any) -> list[tuple[str, str, int]]:  # noqa: F811
    with world["session"].bind.connect() as c:
        return [
            (r.fold_id, r.phase, r.scoring)
            for r in c.execute(sa.select(FOLD_PHASE_CLAIMS).order_by(FOLD_PHASE_CLAIMS.c.scoring))
        ]


def test_a_second_post_of_the_same_phase_is_refused_while_the_first_scores(
    world: Any,  # noqa: F811
) -> None:
    engine = world["session"].bind
    held = Held()
    outcome: dict[str, Any] = {}

    def first() -> None:
        with Session(engine) as s:
            try:
                outcome["first"] = _post(world, held, s, FIRST)
            except BaseException as exc:
                outcome["first"] = exc

    thread = threading.Thread(target=first)
    thread.start()
    try:
        assert held.entered.wait(30)
        # The first request is inside its scoring; its session file is not saved yet, so the
        # second reads the floor as unscored - the race. The claim refuses it.
        second = Scripted(_table(_score(BASE_LP)))
        with Session(engine) as s, pytest.raises(Refusal) as err:
            _post(world, second, s, FIRST)
        assert err.value.code == equivalence.OUT_OF_ORDER
        assert err.value.details["in_progress"] is True
        assert second.calls == []  # it scored nothing
    finally:
        held.release.set()
        thread.join(30)
    assert isinstance(outcome["first"], dict), outcome["first"]
    assert len(held.calls) == 1
    data = equivalence.load_session(FID, root=world["root"])
    assert len(data["floor"]) == 1  # one scoring, from one request
    assert _claims(world) == [(FID, "floor", 0)]


def test_simultaneous_posts_score_once(world: Any) -> None:  # noqa: F811
    """Both requests past the order check before either claims: exactly one scores."""
    engine = world["session"].bind
    barrier = threading.Barrier(2)
    original = equivalence._check_order

    def check_then_wait(phase: str, data: Any) -> None:
        original(phase, data)
        barrier.wait(10)

    scorers = [Scripted(_table(_score(BASE_LP))) for _ in range(2)]
    results: list[Any] = [None, None]

    def post(i: int) -> None:
        with Session(engine) as s:
            try:
                results[i] = _post(world, scorers[i], s, FIRST)
            except BaseException as exc:
                results[i] = exc

    equivalence._check_order = check_then_wait  # type: ignore[assignment]
    try:
        threads = [threading.Thread(target=post, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
    finally:
        equivalence._check_order = original  # type: ignore[assignment]
    refused = [r for r in results if isinstance(r, Refusal)]
    scored = [r for r in results if isinstance(r, dict)]
    assert (len(scored), len(refused)) == (1, 1), results
    assert refused[0].code == equivalence.OUT_OF_ORDER
    assert sum(len(s.calls) for s in scorers) == 1
    assert len(equivalence.load_session(FID, root=world["root"])["floor"]) == 1


def test_a_failed_phase_releases_its_claim(world: Any) -> None:  # noqa: F811
    scorer = Scripted(_table(_score(BASE_LP)))
    with pytest.raises(Refusal) as err:
        equivalence.run_phase(
            world["session"],
            FID,
            "floor",
            FIRST,
            root=world["root"],
            status_reader=lambda: _status(BASE, ["jp_000000000001"]),  # a profile active
            scorer_factory=scorer.factory,
        )
    assert err.value.code == equivalence.MISMATCH
    assert _claims(world) == []
    _post(world, scorer, world["session"], FIRST)  # the phase can be posted again
    assert _claims(world) == [(FID, "floor", 0)]


def test_a_stale_claim_is_taken_over(world: Any) -> None:  # noqa: F811
    """A request that died mid-scoring (a rollout) leaves a claim; past the stale age the next
    post takes it over, and inside it the post is refused."""
    from workers.run_record import utcnow

    session = world["session"]
    session.execute(
        sa.insert(FOLD_PHASE_CLAIMS).values(
            fold_id=FID, phase="floor", scoring=0, claimed_at=utcnow() - timedelta(minutes=5)
        )
    )
    session.commit()
    scorer = Scripted(_table(_score(BASE_LP)))
    with pytest.raises(Refusal):
        _post(world, scorer, session, FIRST)
    assert scorer.calls == []
    session.execute(
        sa.update(FOLD_PHASE_CLAIMS).values(
            claimed_at=utcnow() - equivalence.CLAIM_STALE_AFTER - timedelta(minutes=1)
        )
    )
    session.commit()
    _post(world, scorer, session, FIRST)
    assert len(scorer.calls) == 1
