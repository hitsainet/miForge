"""027 FR-027.1 to FR-027.3, IC-2, IC-3: the read at run start, its pin, the refusal once, the hook.

Negative controls (0xcc/reviews/027_implementation_controls_2026-12-18.md):
M2 (the ``resolve`` call removed from ``services.watchlist_source.pin``), M3 (the refusal written
at every boundary), the run driver's ``prepare`` call and ``tasks.drive_run``'s ``attach`` call
removed (AST payload tests below), the boundary's ``score_watchlist`` call removed.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from clients import activations
from core.errors import Refusal
from services import watchlist_source
from services.scoring.settings import reset_scoring_settings
from tests.support import watchlist_fixtures as wf
from tests.support.loop_fakes import FakeEvaluate, FakeStep, boundary_context
from training import loop, run_log
from training.watchlist import wiring

SRC = Path(__file__).resolve().parents[3] / "src"


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.delenv("ACTIVATION_SOURCE_BASE_URL", raising=False)
    reset_scoring_settings()
    yield
    reset_scoring_settings()


def configure(monkeypatch) -> None:
    monkeypatch.setenv("ACTIVATION_SOURCE_BASE_URL", "http://source.invalid:9000")
    reset_scoring_settings()


class _Record:
    source_kind = "config"
    source_repo = None
    base_model = "tiny"
    source_revision_resolved = None


class TestTheReadAtRunStart:
    def test_one_resolve_per_pin_naming_the_watchlist_capability(self, monkeypatch):
        """M2: one ``resolve`` call, for ``watchlist_scores``; both exports read through it."""
        configure(monkeypatch)
        source = wf.served()
        calls: list[tuple] = []
        real = activations.resolve

        def spy(action, capability="activation_statistics", **kw):
            calls.append((action, capability))
            return real(action, capability, **kw)

        monkeypatch.setattr(activations, "resolve", spy)
        pinned = watchlist_source.pin(wf.block(), transport=source.transport())
        assert isinstance(pinned, watchlist_source.Pinned)
        assert calls == [(watchlist_source.ACTION, "watchlist_scores")]
        assert source.requests == [f"GET {wf.HANDOFF_ROUTE}", f"GET {wf.LENS_ROUTE}"]
        assert pinned.layers == wf.LAYERS
        assert [c["token_ids"] for c in pinned.concepts] == [list(t) for t in wf.CONCEPT_IDS]
        assert len(pinned.lens_sha256) == 64 and len(pinned.watchlist_sha256) == 64

    def test_unconfigured_is_a_recorded_refusal_not_an_error(self):
        outcome = watchlist_source.pin(wf.block())
        assert isinstance(outcome, watchlist_source.NotPinned)
        assert outcome.code == "watchlist_scores_not_configured"

    @pytest.mark.parametrize(
        ("change", "code"),
        [
            ({"name": "other"}, "watchlist_not_in_handoff"),
            ({"definition_id": "jlens.unknown/1"}, "watchlist_definition_unknown"),
        ],
    )
    def test_refusals_at_run_start(self, monkeypatch, change, code):
        configure(monkeypatch)
        source = wf.served(**change)
        with pytest.raises(Refusal) as caught:
            watchlist_source.pin(wf.block(), transport=source.transport())
        assert caught.value.code == code

    def test_a_lens_that_is_not_the_named_one_is_refused(self, monkeypatch):
        configure(monkeypatch)
        source = wf.served()
        source.lens = wf.lens_bytes(wf.lens_tensors(seed=99))
        with pytest.raises(Refusal) as caught:
            watchlist_source.pin(wf.block(), transport=source.transport())
        assert caught.value.code == "watchlist_lens_mismatch"

    def test_a_legacy_pickle_lens_is_refused_before_loading(self):
        import pickle

        with pytest.raises(Refusal) as caught:
            watchlist_source.load_lens(pickle.dumps({"J": {}}), d_model=wf.D_MODEL)
        assert caught.value.details["reason"] == "legacy_pickle_format"

    def test_an_invalid_handoff_is_refused(self, monkeypatch):
        configure(monkeypatch)
        source = wf.served()
        del source.document["watchlists"]
        with pytest.raises(Refusal) as caught:
            watchlist_source.pin(wf.block(), transport=source.transport())
        assert caught.value.code == "watchlist_handoff_invalid"


def _run(tmp_path, setup, *, steps=3, session=None, start_step=0):
    ctx = boundary_context(
        run_id="run-w",
        log_path=tmp_path / "run.jsonl",
        take_step=FakeStep(),
        evaluate=FakeEvaluate(),
        stop_conditions={"step_count": {"total": steps}},
        test_every=1,
        retention_every=1,
        session=session,
    )
    scorer = wiring.attach(
        ctx,
        setup,
        module=wf.tiny_model(),
        tokenizer=wf.CharTokenizer(),
        record=_Record(),
        run_id="run-w",
        log_path=ctx.log_path,
        session=session,
        start_step=start_step,
    )
    result = loop.run(ctx, max_steps=steps, evaluate_step_zero=True, run_end_save=False)
    wiring.detach("run-w", session)
    return ctx, scorer, result


def _setup(monkeypatch, **kw):
    configure(monkeypatch)
    source = wf.served()
    pinned = watchlist_source.pin(wf.block(), transport=source.transport())
    return wiring.WatchlistSetup(
        sample={"part_id": "part-1", "split": None, "size": 3, "seed": 11},
        every=kw.get("every", 1),
        pinned=pinned,
        prompts=list(wf.PROMPTS),
    )


class TestTheHook:
    def test_the_refusal_is_recorded_ONCE_and_the_run_completes(self, tmp_path):
        """IC-3, NC M3: one refusal block whatever the number of boundaries; the run trains on."""
        setup = wiring.WatchlistSetup(
            sample={"part_id": "p", "split": None, "size": 1, "seed": 0},
            every=1,
            refused=watchlist_source.NotPinned("watchlist_scores_not_configured", "not configured"),
        )
        ctx, scorer, result = _run(tmp_path, setup, steps=4)
        assert scorer is None and ctx.score_watchlist is None
        blocks = list(run_log.read_blocks(ctx.log_path, block="watchlist"))
        assert len(blocks) == 1
        assert blocks[0]["refused"]["code"] == "watchlist_scores_not_configured"
        assert result.stopped_because == "step_count" and result.last_step == 4

    def test_one_block_per_cadenced_boundary_after_the_evaluation(self, monkeypatch, tmp_path):
        """IC-2: scored in the evaluation phase after ``evaluate``, before the save; the pin
        first."""
        ctx, scorer, _result = _run(tmp_path, _setup(monkeypatch), steps=3)
        blocks = list(run_log.read_blocks(ctx.log_path, block="watchlist"))
        assert blocks[0]["pin"] is not None
        scored = [b for b in blocks if b["scores"]]
        assert [b["step"] for b in scored] == [0, 1, 2, 3]
        assert scorer.calls == 4

    def test_the_hook_runs_after_evaluate_and_before_save(self, monkeypatch, tmp_path):
        from training.boundary import run_boundary

        order: list[str] = []
        ctx = boundary_context(
            evaluate=lambda s: order.append("test"),
            save=lambda s: order.append("save"),
            save_every=1,
            score_watchlist=lambda s: order.append("watchlist"),
            watchlist_every=1,
        )
        outcome = run_boundary(ctx, step=1, round_number=0)
        assert order == ["test", "watchlist", "save"]
        assert outcome.effects[:4] == ["step", "test", "watchlist", "save"]

    def test_off_cadence_the_hook_is_not_called(self):
        from training.boundary import run_boundary

        calls: list[int] = []
        ctx = boundary_context(score_watchlist=calls.append, watchlist_every=2)
        run_boundary(ctx, step=1, round_number=0)
        run_boundary(ctx, step=2, round_number=0)
        assert calls == [2]

    def test_an_attached_run_records_not_resident_once(self, monkeypatch, tmp_path):
        setup = _setup(monkeypatch)
        ctx = boundary_context(log_path=tmp_path / "run.jsonl")
        assert (
            wiring.attach(
                ctx,
                setup,
                module=None,
                tokenizer=None,
                record=_Record(),
                run_id="run-w",
                log_path=ctx.log_path,
                session=None,
                start_step=0,
            )
            is None
        )
        blocks = list(run_log.read_blocks(ctx.log_path, block="watchlist"))
        assert [b["refused"]["code"] for b in blocks] == ["watchlist_model_not_resident"]


class TestTheProductionCallers:
    """The callers, asserted by AST with their payload: a helper that is never called is the
    defect class this project records (mutation survivors cluster on callers)."""

    @staticmethod
    def _calls(path: Path, function: str, attr: str) -> list[ast.Call]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function
        )
        return [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == attr
        ]

    def test_the_run_driver_prepares_once_and_hands_it_to_the_loop(self):
        path = SRC / "training" / "run_driver.py"
        prepare = self._calls(path, "drive_recorded_run", "prepare")
        assert len(prepare) == 1
        assert ast.unparse(prepare[0]) == "watchlist_run.prepare(definition, session=session)"
        drive = self._calls(path, "drive_recorded_run", "drive_run")
        assert len(drive) == 1
        passed = {kw.arg: ast.unparse(kw.value) for kw in drive[0].keywords}
        assert passed["watchlist"] == "watchlist"

    def test_drive_run_attaches_the_watchlist_once_with_the_live_objects(self):
        path = SRC / "training" / "tasks.py"
        calls = self._calls(path, "drive_run", "attach")
        assert len(calls) == 1
        call = calls[0]
        assert [ast.unparse(a) for a in call.args] == ["boundary_ctx", "watchlist"]
        passed = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        assert passed == {
            "module": "stepped.module",
            "tokenizer": "acquired.tokenizer",
            "record": "acquired.record",
            "run_id": "run_id",
            "log_path": "writer.log_path",
            "session": "session",
            "start_step": "start_step",
        }

    def test_training_imports_no_client(self):
        """FR-027.3 / 1.4: nothing under training/watchlist/ reaches a client or the inference
        server; the read is the service layer's, through the activation source only."""
        for path in sorted((SRC / "training" / "watchlist").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names]
                    if isinstance(node, ast.ImportFrom) and node.module:
                        names.append(node.module)
                    assert not any(n.split(".")[0] == "clients" for n in names), path
        source = (SRC / "services" / "watchlist_source.py").read_text(encoding="utf-8")
        assert "clients.miserver" not in source and "from clients import miserver" not in source


def test_the_pin_record_carries_digests_only():
    record = json.dumps(
        watchlist_source.Pinned(
            watchlist="w",
            handoff_id="h",
            definition_id="d",
            aggregation="mean",
            layers=(0,),
            concepts=(),
            control_token_ids=(),
            lens_slug="s",
            lens_identity=None,
            watchlist_sha256="a" * 64,
            lens_sha256="b" * 64,
        ).record()
    )
    assert 'lens"' not in record and "concepts" not in record
