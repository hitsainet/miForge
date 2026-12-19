"""027 review R1 (2026-12-19): the fixes, each with the test its negative control turns red.

Controls are recorded in ``0xcc/reviews/027_review_R1_2026-12-19.md``.
"""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import sqlalchemy as sa

from clients import activations
from core.errors import Refusal
from services import watchlist_source
from services.scoring.settings import reset_scoring_settings
from tests.support import watchlist_fixtures as wf
from tests.support.jobs import insert_run, memory_engine, session_for
from training.stop.base import StopContext
from training.stop.watchlist_limit import CONDITION, cadenced_rows
from training.watchlist import hook
from training.watchlist.tables import WATCHLIST_SCORES

RUN = "run-r1"


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setenv("ACTIVATION_SOURCE_BASE_URL", "http://source.invalid:9000")
    reset_scoring_settings()
    yield
    reset_scoring_settings()


# ---- #6: read_bytes streams and stops at the bound -------------------------------------------


class _Body(httpx.SyncByteStream):
    """A response body that counts the chunks the reader pulled."""

    def __init__(self, chunks: int, size: int) -> None:
        self.chunks, self.size, self.pulled = chunks, size, 0

    def __iter__(self):
        for _ in range(self.chunks):
            self.pulled += 1
            yield b"x" * self.size


def _probe(handler):
    return activations.Probe(action="reading a lens", transport=httpx.MockTransport(handler))


class TestReadBytesStreams:
    def test_a_declared_length_over_the_bound_is_refused_before_the_body(self):
        body = _Body(chunks=10, size=100)

        def handle(_request):
            return httpx.Response(200, headers={"Content-Length": "1000"}, stream=body)

        with _probe(handle) as probe, pytest.raises(Refusal) as caught:
            probe.read_bytes("/lens", max_bytes=500)
        assert caught.value.details["bound"] == 500 and caught.value.details["size"] == 1000
        assert body.pulled == 0

    def test_an_undeclared_body_stops_once_past_the_bound(self):
        body = _Body(chunks=10, size=100)
        with (
            _probe(lambda _r: httpx.Response(200, stream=body)) as probe,
            pytest.raises(Refusal) as caught,
        ):
            probe.read_bytes("/lens", max_bytes=250)
        assert caught.value.details["size"] == 300
        assert body.pulled == 3, "the reader must stop at the first chunk past the bound"

    def test_a_body_within_the_bound_is_returned_whole(self):
        body = _Body(chunks=3, size=100)
        with _probe(lambda _r: httpx.Response(200, stream=body)) as probe:
            assert probe.read_bytes("/lens", max_bytes=300) == b"x" * 300


# ---- M19: the zip-expansion guard -----------------------------------------------------------


def test_a_lens_zip_declaring_more_than_its_bytes_is_refused_before_loading():
    """M19: a deflated member that expands far beyond the file is refused by its declared
    size, before ``torch.load`` decompresses anything."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("archive/data.pkl", b"\0" * 1_000_000)
    raw = buf.getvalue()
    assert len(raw) < 100_000
    with pytest.raises(Refusal) as caught:
        watchlist_source.load_lens(raw, d_model=wf.D_MODEL)
    assert caught.value.details["reason"] == "expansion"


# ---- #4: scope and the BOS rule -------------------------------------------------------------


class TestScopeAndBos:
    @pytest.mark.parametrize("scope", ["response", "last_user"])
    def test_an_unimplemented_scope_is_refused_at_pin_time(self, scope):
        source = wf.served()
        source.document["watchlists"][0]["scoring"]["calibration"]["scope"] = scope
        with pytest.raises(Refusal) as caught:
            watchlist_source.pin(wf.block(), transport=source.transport())
        assert caught.value.code == "watchlist_scope_unsupported"
        assert caught.value.details["scope"] == scope

    @pytest.mark.parametrize(
        ("scope", "pinned"), [("all", "all"), ("prompt", "prompt"), (None, "all")]
    )
    def test_the_scored_scopes_pin(self, scope, pinned):
        source = wf.served()
        source.document["watchlists"][0]["scoring"]["calibration"]["scope"] = scope
        outcome = watchlist_source.pin(wf.block(), transport=source.transport())
        assert outcome.scope == pinned and outcome.record()["scope"] == pinned

    def test_the_vectors_first_ids_are_pinned(self):
        source = wf.served()
        vectors = source.document["watchlists"][0]["scoring"]["test_vectors"]["vectors"]
        outcome = watchlist_source.pin(wf.block(), transport=source.transport())
        assert outcome.vector_first_ids == tuple(v["prompt_token_ids"][0] for v in vectors)

    @pytest.mark.parametrize(
        ("firsts", "bos", "rule"),
        [((1, 1), 1, "prepend"), ((5, 6), 1, "strip"), ((1, 1), None, "as_tokenized")],
    )
    def test_the_bos_rule_follows_the_vectors(self, firsts, bos, rule):
        assert hook.bos_rule(firsts, bos) == rule

    def test_vectors_that_disagree_are_refused(self):
        with pytest.raises(Refusal) as caught:
            hook.bos_rule((1, 5), 1)
        assert caught.value.code == "watchlist_bos_rule_ambiguous"

    @pytest.mark.parametrize(
        ("ids", "rule", "out"),
        [
            ([7, 8], "prepend", [1, 7, 8]),
            ([1, 7], "prepend", [1, 7]),
            ([1, 7], "strip", [7]),
            ([7], "strip", [7]),
            ([1, 7], "as_tokenized", [1, 7]),
        ],
    )
    def test_the_rule_applies(self, ids, rule, out):
        assert hook.apply_bos_rule(ids, rule, 1) == out

    def test_the_scorer_tokenizes_by_the_rule(self):
        class BosTokenizer(wf.CharTokenizer):
            bos_token_id = 1

        source = wf.served()
        pinned = watchlist_source.pin(wf.block(), transport=source.transport())
        assert set(pinned.vector_first_ids) == {1}  # the cases' vectors start with id 1
        scorer = hook.WatchlistScorer(
            pinned,
            module=wf.tiny_model(),
            tokenizer=BosTokenizer(),
            prompts=wf.PROMPTS,
            sample={"part_id": "p", "split": None, "size": 2, "seed": 0},
            run_id=RUN,
            log_path=None,
            session=None,
            base_identity={},
        )
        assert scorer.bos_rule == "prepend"
        assert all(ids[0] == 1 for ids in scorer.token_ids)
        assert scorer.sample_record["bos_rule"] == "prepend"

    def test_an_unpinned_scope_never_reads_as_all(self):
        with pytest.raises(Refusal):
            hook.scope_mask("response", 4)
        assert hook.scope_mask("prompt", 3) == [True, True, True]


# ---- M14: the module's mode after a scored boundary -----------------------------------------


@pytest.mark.parametrize("training", [True, False])
def test_the_module_mode_is_restored_after_scoring(training):
    source = wf.served()
    pinned = watchlist_source.pin(wf.block(), transport=source.transport())
    module = wf.tiny_model()
    module.train(training)
    scorer = hook.WatchlistScorer(
        pinned,
        module=module,
        tokenizer=wf.CharTokenizer(),
        prompts=wf.PROMPTS,
        sample={"part_id": "p", "split": None, "size": 2, "seed": 0},
        run_id=RUN,
        log_path=None,
        session=None,
        base_identity={},
    )
    scorer(1)
    assert module.training is training


# ---- #1, M5, M13: what watchlist_limit reads ------------------------------------------------


def _row(session, step, score, *, at, out_of_cadence=False):
    session.execute(
        sa.insert(WATCHLIST_SCORES).values(
            run_id=RUN,
            step=step,
            concept_index=0,
            concept=" test",
            score=score,
            scale="s",
            n=1,
            lens_fresh=step == 0,
            lens_check="match" if step == 0 else "stale",
            out_of_cadence=out_of_cadence,
            watchlist_sha256="a" * 64,
            lens_sha256="b" * 64,
            created_at=at,
        )
    )


@pytest.fixture
def session():
    engine = memory_engine()
    with session_for(engine) as s:
        insert_run(s, RUN, status="running")
        yield s


def _verdict(session, step, **config):
    base = {"concept": 0, "bound": 1.0, "direction": "above", "consecutive_boundaries": 1}
    return CONDITION.evaluate(
        StopContext(run_id=RUN, step=step, round=0, session=session), {**base, **config}
    )


T0 = datetime(2026, 12, 19, tzinfo=UTC)


def test_the_step_zero_baseline_is_no_boundary(session):
    """#1: a baseline beyond the bound with a count of 2 does not stop at the first trained
    boundary."""
    _row(session, 0, 5.0, at=T0)
    _row(session, 1, 5.0, at=T0 + timedelta(seconds=1))
    assert [r["step"] for r in cadenced_rows(session, RUN, 0, 5)] == [1]
    assert _verdict(session, 1, consecutive_boundaries=2).triggered is False
    _row(session, 2, 5.0, at=T0 + timedelta(seconds=2))
    assert _verdict(session, 2, consecutive_boundaries=2).triggered is True


@pytest.mark.parametrize("direction", ["above", "below"])
def test_a_score_exactly_at_the_bound_is_not_beyond_it(session, direction):
    """M5: the bound is strict: equal is not beyond, in either direction."""
    _row(session, 1, 1.0, at=T0)
    assert _verdict(session, 1, direction=direction).triggered is False
    above = _verdict(session, 1, direction=direction, bound=0.5 if direction == "above" else 1.5)
    assert above.triggered is True


def test_the_newest_row_of_a_step_wins(session):
    """M13: a re-score of a step appends; the newest one counts, whatever the insert order."""
    _row(session, 1, 5.0, at=T0 + timedelta(seconds=9))
    _row(session, 1, 0.0, at=T0)
    (row,) = cadenced_rows(session, RUN, 0, 1)
    assert row["score"] == 5.0
    assert _verdict(session, 1).triggered is True


def test_the_rebuilt_row_keeps_the_blocks_time(session):
    """M13: the block records ``created_at`` and the index takes it, so a rebuild is exact."""
    block = {
        "run_id": RUN,
        "step": 3,
        "created_at": "2026-12-19T01:02:03+00:00",
        "out_of_cadence": False,
        "refused": None,
        "scale": "s",
        "lens_fresh": False,
        "lens_check": "stale",
        "watchlist_sha256": "a" * 64,
        "lens_sha256": "b" * 64,
        "scores": [{"concept_index": 0, "concept": " test", "score": 1.5, "n": 2}],
    }
    hook.index_block(session, block)
    at = session.execute(sa.select(WATCHLIST_SCORES.c.created_at)).scalar_one()
    assert at.replace(tzinfo=UTC) == datetime(2026, 12, 19, 1, 2, 3, tzinfo=UTC)


def test_a_scorer_never_reads_an_unpinned_scope_as_all():
    """#4 (N4c's survivor): the scorer's window comes from the pinned scope. A scope that did not
    pass the pin (here forced) is refused at the score, never read as every position."""
    import dataclasses

    source = wf.served()
    pinned = dataclasses.replace(
        watchlist_source.pin(wf.block(), transport=source.transport()), scope="response"
    )
    scorer = hook.WatchlistScorer(
        pinned,
        module=wf.tiny_model(),
        tokenizer=wf.CharTokenizer(),
        prompts=wf.PROMPTS,
        sample={"part_id": "p", "split": None, "size": 1, "seed": 0},
        run_id=RUN,
        log_path=None,
        session=None,
        base_identity={},
    )
    with pytest.raises(Refusal) as caught:
        scorer(1)
    assert caught.value.code == "watchlist_scope_unsupported"
