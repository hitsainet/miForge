"""027 at run level: blocks per boundary, freshness, the stop, the ad-hoc row, no manifest field,
no prompt text anywhere it is written (FR-027.5 to FR-027.9; FR security 2.4).

Negative controls (0xcc/reviews/027_implementation_controls_2026-12-18.md): M4 (lens_fresh from a
digest), M5 (a watchlist field in a manifest schema), M6 (the registration removed), M7 (out-of-
cadence rows read by the condition), M8 (consecutive_boundaries off by one), the boundary call
removed.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
import sqlalchemy as sa

from services import watchlist_source
from services.scoring.settings import reset_scoring_settings
from tests.support import watchlist_fixtures as wf
from tests.support.jobs import insert_run, memory_engine, session_for
from tests.support.loop_fakes import FakeEmit, FakeEvaluate, FakeStep, boundary_context
from training import loop, run_log
from training.stop.watchlist_limit import cadenced_rows
from training.watchlist import hook, wiring
from training.watchlist.tables import WATCHLIST_SCORES

REPO = Path(__file__).resolve().parents[3]
RUN = "run-w"


class _Record:
    source_kind = "hub"
    source_repo = "example-org/example-model"
    base_model = "example-org/example-model"
    source_revision_resolved = "a1" * 20


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv("ACTIVATION_SOURCE_BASE_URL", "http://source.invalid:9000")
    reset_scoring_settings()
    source = wf.served()
    pinned = watchlist_source.pin(wf.block(), transport=source.transport())
    yield wiring.WatchlistSetup(
        sample={"part_id": "part-1", "split": None, "size": 3, "seed": 11},
        every=1,
        pinned=pinned,
        prompts=list(wf.PROMPTS),
    )
    reset_scoring_settings()


@pytest.fixture
def engine():
    engine = memory_engine()
    with session_for(engine) as session:
        insert_run(session, RUN, status="running")
        session.commit()
    return engine


def drive(engine, tmp_path, setup, *, conditions, steps=6, emit=None):
    with session_for(engine) as session:
        ctx = boundary_context(
            run_id=RUN,
            session=session,
            log_path=tmp_path / "run.jsonl",
            take_step=FakeStep(),
            evaluate=FakeEvaluate(),
            emit=emit or FakeEmit(),
            stop_conditions={"step_count": {"total": steps}, **conditions},
            test_every=1,
            retention_every=1,
        )
        wiring.attach(
            ctx,
            setup,
            module=wf.tiny_model(),
            tokenizer=wf.CharTokenizer(),
            record=_Record(),
            run_id=RUN,
            log_path=ctx.log_path,
            session=session,
            start_step=0,
        )
        result = loop.run(ctx, max_steps=steps, evaluate_step_zero=False, run_end_save=False)
        wiring.detach(RUN, session)
        session.commit()
    return ctx, result


def limit(**kw):
    config = {"concept": " test", "bound": -1e9, "direction": "above", "consecutive_boundaries": 3}
    config.update(kw)
    return {"watchlist_limit": config}


class TestTheStop:
    def test_the_run_stops_after_the_stated_number_of_cadenced_crossings(
        self, engine, tmp_path, setup
    ):
        """FR-027.7, M6, M8: every score is above -1e9, so the third cadenced boundary stops."""
        _ctx, result = drive(engine, tmp_path, setup, conditions=limit())
        assert result.stopped_because == "watchlist_limit"
        assert result.last_step == 3

    def test_a_bound_never_crossed_does_not_stop(self, engine, tmp_path, setup):
        _ctx, result = drive(engine, tmp_path, setup, conditions=limit(bound=1e9), steps=4)
        assert result.stopped_because == "step_count"

    def test_by_concept_index_too(self, engine, tmp_path, setup):
        _ctx, result = drive(
            engine, tmp_path, setup, conditions=limit(concept=1, consecutive_boundaries=1)
        )
        assert result.stopped_because == "watchlist_limit" and result.last_step == 1

    def test_an_out_of_cadence_crossing_does_not_stop(self, engine, tmp_path, setup):
        """M7: an ad-hoc row is stored marked and never read by the condition."""
        from training.stop.base import StopContext
        from training.stop.watchlist_limit import CONDITION

        with session_for(engine) as session:
            ctx = boundary_context(run_id=RUN, session=session, log_path=tmp_path / "run.jsonl")
            scorer = wiring.attach(
                ctx,
                setup,
                module=wf.tiny_model(),
                tokenizer=wf.CharTokenizer(),
                record=_Record(),
                run_id=RUN,
                log_path=ctx.log_path,
                session=session,
                start_step=0,
            )
            assert scorer is not None
            scorer(5, out_of_cadence=True)
            rows = session.execute(sa.select(WATCHLIST_SCORES)).mappings().all()
            assert rows and all(r["out_of_cadence"] for r in rows)
            verdict = CONDITION.evaluate(
                StopContext(run_id=RUN, step=5, round=0, session=session),
                {
                    "concept": " test",
                    "bound": -1e9,
                    "direction": "above",
                    "consecutive_boundaries": 1,
                },
            )
            assert verdict.triggered is False
            assert cadenced_rows(session, RUN, " test", 5) == []

    def test_score_now_records_a_request_or_says_why_not(self, engine, tmp_path, setup):
        """Review R1 #3: the API answers pending (the request recorded for the worker), or
        refused by name; never a score of weights it does not hold."""
        from models.run import Run
        from training.watchlist.tables import WATCHLIST_SCORE_REQUESTS

        log = tmp_path / "run.jsonl"
        pin = {
            **setup.pinned.record(),
            "acquired_identity": hook.identity_of(_Record(), None),
            "acquired_at_step": 0,
        }
        run_log.append(log, hook.pin_block(RUN, 0, pin))
        with session_for(engine) as session:
            run = session.get(Run, RUN)
            first = wiring.score_now(session, run, log_path=log)
            second = wiring.score_now(session, run, log_path=log)
            assert first["status"] == second["status"] == "pending"
            assert first["scored"] is False and first["requested_at"]
            rows = session.execute(sa.select(WATCHLIST_SCORE_REQUESTS)).mappings().all()
            assert [(r["run_id"], r["request_count"]) for r in rows] == [(RUN, 2)]
            run.status = "completed"
            done = wiring.score_now(session, run, log_path=log)
            assert done["status"] == "refused"
            assert done["refused"]["code"] == "watchlist_run_not_training"
            assert wiring.score_now(session, run, log_path=tmp_path / "none.jsonl") is None
            refused_log = tmp_path / "refused.jsonl"
            run_log.append(refused_log, hook.refusal_block(RUN, 0, "watchlist_x", "why"))
            run.status = "running"
            answer = wiring.score_now(session, run, log_path=refused_log)
            assert answer["status"] == "refused" and answer["refused"]["code"] == "watchlist_x"


class TestFreshness:
    def test_step_zero_is_fresh_and_every_step_after_is_not(
        self, engine, tmp_path, setup, monkeypatch
    ):
        """FR-027.6, M4: by identity. The handoff's identity is the hub load's; at step 0 the run's
        identity matches it, and the first optimizer step makes it stale whatever the digests."""
        setup.pinned.lens_identity = {
            "repo_id": "example-org/example-model",
            "revision": "a1" * 20,
            "quantization": None,
            "dtype": "float32",
            "origin": "hub",
            "weights_sha256": None,
            "base": None,
            "commits_since_load": 0,
            "unrecorded": {"weights_sha256": "counted_not_hashed", "quantization": "unquantized"},
        }
        with session_for(engine) as session:
            ctx = boundary_context(
                run_id=RUN,
                session=session,
                log_path=tmp_path / "run.jsonl",
                take_step=FakeStep(),
                evaluate=FakeEvaluate(),
                stop_conditions={"step_count": {"total": 2}},
            )
            wiring.attach(
                ctx,
                setup,
                module=wf.tiny_model(),
                tokenizer=wf.CharTokenizer(),
                record=_Record(),
                run_id=RUN,
                log_path=ctx.log_path,
                session=session,
                start_step=0,
            )
            loop.run(ctx, max_steps=2, evaluate_step_zero=True, run_end_save=False)
        scored = [
            b for b in run_log.read_blocks(tmp_path / "run.jsonl", block="watchlist") if b["scores"]
        ]
        assert [(b["step"], b["lens_fresh"]) for b in scored] == [(0, True), (1, False), (2, False)]
        assert scored[1]["freshness_sentence"] == (
            "read through the lens of example-org/example-model@" + "a1" * 20
        )
        assert scored[1]["lens_check"] == "stale"

    def test_no_identity_reads_not_checked_and_not_fresh(self):
        got = hook.freshness(None, {"repo_id": "x"})
        assert got["lens_fresh"] is False and got["lens_check"] == "not_checked"


class TestNothingLeaks:
    def test_no_prompt_text_in_the_log_rows_events_or_the_answer(self, engine, tmp_path, setup):
        """FR security 2.4: search every written form - raw, JSON-escaped and base64 - and pin
        the block's exact field set so a new field carrying text is a red here."""
        emit = FakeEmit()
        ctx, _ = drive(engine, tmp_path, setup, conditions={}, steps=2, emit=emit)
        log_bytes = ctx.log_path.read_bytes()
        with session_for(engine) as session:
            rows = [dict(r) for r in session.execute(sa.select(WATCHLIST_SCORES)).mappings()]
        from api.v1.endpoints.scoring import run_watchlist_scores

        with session_for(engine) as session:
            from unittest import mock

            with mock.patch("training.tasks.run_log_root", lambda _root: tmp_path):
                (tmp_path / RUN).mkdir(exist_ok=True)
                (tmp_path / RUN / "run.jsonl").write_bytes(log_bytes)
                answer = run_watchlist_scores(RUN, session)
        haystacks = [
            log_bytes.decode("utf-8"),
            json.dumps(rows, default=str),
            json.dumps(emit.events, default=str),
            json.dumps(answer),
        ]
        for prompt in wf.PROMPTS:
            forms = {
                prompt,
                json.dumps(prompt)[1:-1],
                base64.b64encode(prompt.encode()).decode(),
                prompt[:12],
            }
            for hay in haystacks:
                for form in forms:
                    assert form not in hay, f"prompt text reached a written payload: {form!r}"
        for block in run_log.read_blocks(ctx.log_path, block="watchlist"):
            assert set(block) == {
                "block",
                "run_id",
                "step",
                "created_at",
                "out_of_cadence",
                "pin",
                "refused",
                "sample",
                "lens_check",
                "lens_fresh",
                "freshness_sentence",
                "current_identity",
                "watchlist_sha256",
                "lens_sha256",
                "scale",
                "scores",
            }
            for entry in block["scores"]:
                assert set(entry) == {"concept_index", "concept", "score", "n"}
        assert set(rows[0]) == {c.name for c in WATCHLIST_SCORES.columns}
        assert answer["concepts"] and answer["pin"]["watchlist"] == "watch"


class TestNoManifestField:
    @pytest.mark.parametrize("name", ["checkpoint-manifest-v1.json", "adapter-manifest-v1.json"])
    def test_no_manifest_schema_carries_a_watchlist_field(self, name):
        """FR-027.5 (FR-004.34's rule), M5: a manifest validated against these closed schemas
        cannot carry a watchlist field, and the schemas name none."""
        text = (REPO / "docs" / "schemas" / name).read_text(encoding="utf-8").lower()
        assert "watchlist" not in text and "lens_fresh" not in text

    def test_the_scorer_writes_no_manifest(self):
        """FR-027.5. Since the hub-root freshness fix (2026-12-24) the hook READS a saved base's
        manifest (``hub_root_of``), so a bare word search no longer fits: the guard is that the
        hook's only names from the manifest and writer modules are ``read`` and ``WEIGHTS_NAME``,
        and it calls nothing named like a write."""
        import ast

        tree = ast.parse(
            (REPO / "backend" / "src" / "training" / "watchlist" / "hook.py").read_text()
        )
        imported: dict[str, set[str]] = {}
        aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    imported.setdefault(f"{node.module}.{alias.name}", set())
                    if alias.name == "manifest":
                        aliases.add(alias.asname or alias.name)
        assert "services.checkpoints.manifest" in imported  # the read this guard watches
        used = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
        }
        assert used == {"read"}, used
        writer = {k for k in imported if k.startswith("services.checkpoints.writer.")}
        assert writer <= {"services.checkpoints.writer.WEIGHTS_NAME"}, writer
        called = {
            node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        }
        assert not {c for c in called if "write" in c.lower() or "publish" in c.lower()}, called


class TestReindex:
    def test_the_index_rebuilt_from_the_log_equals_the_live_one(self, engine, tmp_path, setup):
        from training.watchlist.reindex import rebuild_watchlist_index

        drive(engine, tmp_path, setup, conditions={}, steps=2)
        (tmp_path / "logs" / RUN).mkdir(parents=True)
        (tmp_path / "logs" / RUN / "run.jsonl").write_bytes((tmp_path / "run.jsonl").read_bytes())
        cols = [
            "run_id",
            "step",
            "concept_index",
            "concept",
            "score",
            "n",
            "lens_fresh",
            "out_of_cadence",
        ]
        with session_for(engine) as session:
            live = sorted(
                tuple(r[c] for c in cols)
                for r in session.execute(sa.select(WATCHLIST_SCORES)).mappings()
            )
            written = rebuild_watchlist_index(session, log_root=tmp_path / "logs", run_id=RUN)
            rebuilt = sorted(
                tuple(r[c] for c in cols)
                for r in session.execute(sa.select(WATCHLIST_SCORES)).mappings()
            )
        assert written == len(live) == 4  # steps 1 and 2, two concepts (no step-0 baseline here)
        assert rebuilt == live


class TestResumeReadsTheSamePin:
    """FR-027.2: a resumed run re-reads the exports and refuses by name when they changed."""

    def _attach(self, engine, tmp_path, setup, start_step):
        with session_for(engine) as session:
            ctx = boundary_context(
                run_id=RUN,
                session=session,
                log_path=tmp_path / "run.jsonl",
                take_step=FakeStep(),
                evaluate=FakeEvaluate(),
                emit=FakeEmit(),
                stop_conditions={"step_count": {"total": 2}},
                test_every=1,
                retention_every=1,
            )
            try:
                return wiring.attach(
                    ctx,
                    setup,
                    module=wf.tiny_model(),
                    tokenizer=wf.CharTokenizer(),
                    record=_Record(),
                    run_id=RUN,
                    log_path=ctx.log_path,
                    session=session,
                    start_step=start_step,
                )
            finally:
                wiring.detach(RUN, session)

    def test_the_same_exports_resume(self, engine, tmp_path, setup):
        self._attach(engine, tmp_path, setup, 0)
        assert self._attach(engine, tmp_path, setup, 3) is not None

    def test_a_changed_lens_refuses_by_name(self, engine, tmp_path, setup):
        import hashlib

        from core.errors import Refusal

        self._attach(engine, tmp_path, setup, 0)
        raw = wf.lens_bytes(wf.lens_tensors(seed=5))
        changed = wf.Source(wf.handoff(hashlib.sha256(raw).hexdigest()), raw)
        moved = wiring.WatchlistSetup(
            sample=setup.sample,
            every=1,
            refused=None,
            prompts=setup.prompts,
            pinned=watchlist_source.pin(wf.block(), transport=changed.transport()),
        )
        with pytest.raises(Refusal) as caught:
            self._attach(engine, tmp_path, moved, 3)
        assert caught.value.code == "watchlist_changed_since_start"
        assert caught.value.details["field"] in {"watchlist_sha256", "lens_sha256"}


class TestTheReindexCommandRebuildsIt:
    """The reindex command's own pass (services.reindex) reaches the watchlist rebuild: a run
    log's watchlist rows come back after the index is emptied (ADR-004)."""

    def test_the_command_pass_counts_and_restores_the_rows(
        self, engine, tmp_path, setup, monkeypatch
    ):
        from services import reindex
        from training import tasks

        drive(engine, tmp_path, setup, conditions={}, steps=2)
        (tmp_path / "logs" / RUN).mkdir(parents=True)
        (tmp_path / "logs" / RUN / "run.jsonl").write_bytes((tmp_path / "run.jsonl").read_bytes())
        monkeypatch.setattr(tasks, "run_log_root", lambda _root=None: tmp_path / "logs")
        with session_for(engine) as session:
            session.execute(sa.delete(WATCHLIST_SCORES))
            report = reindex.ReindexReport()
            reindex._rebuild_run_log_indexes(session, report)
            count = session.execute(
                sa.select(sa.func.count()).select_from(WATCHLIST_SCORES)
            ).scalar()
        assert report.watchlist_scores == count == 4
