"""A recorded DPO run completes steps against a bound reference  (FR-028.2; N-03).

Before feature 028 DPO could not complete one step outside a test: ``frozen_copy`` refused
``dpo_reference_model_unavailable`` and ``precomputed`` refused ``dpo_reference_logprobs_missing``,
because nothing in production supplied either input (findings N-03). Every unit test injected
its own reference.

Driven through ``run_driver.drive_recorded_run`` from a recorded definition with the real
preference-pairs source over a real imported pairs part, the real objective and the real
optimizer, on a tiny CPU model. Only acquisition is replaced (it returns the tiny model). A spy
wraps each reference realisation's ``for_pair`` and records which realisation answered for
which pair: two steps of two pairs is four calls, with these prompt ids, from this realisation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.config import Settings, reset_settings
from core.errors import Refusal
from tests.support import db as support_db
from tests.support import signal_fixtures as fixtures
from tests.support.enh018 import Tok, tiny
from tests.support.jobs import insert_run, read_run, session_for
from training import run_driver, tasks
from training.acquisition.base import (
    AcquiredModel,
    AcquisitionMode,
    AcquisitionRecord,
    SourceKind,
)
from training.objectives import reference as reference_module
from training.signals.settings import reset_signal_settings

RUN = "run-dpo-ref"
START_SHA = "b" * 64
CHECKPOINT_SHA = "d" * 64
PAIRS = [("good one", "bad"), ("yes!", "a longer no"), ("fine", "worse"), ("ok", "nope")]
RECORD = AcquisitionRecord(
    mode=AcquisitionMode.LOAD,
    source_kind=SourceKind.HUB,
    source_repo="org/tiny",
    source_revision_requested="main",
    source_revision_resolved="c" * 40,
    starting_weights_sha256=START_SHA,
    base_model="org/tiny",
    parent=None,
    param_count=1000,
)


class SavingTok(Tok):
    def save_pretrained(self, directory: Any, **_: Any) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer.json").write_text("{}", encoding="utf-8")
        (target / "tokenizer_config.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in ("checkpoints", "trainer-state", "runs"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(
        "core.config._settings",
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            trainer_state_root=tmp_path / "trainer-state",
            checkpoint_root=tmp_path / "checkpoints",
        ),
    )
    monkeypatch.delenv("SIGNAL_DPO_BETA", raising=False)
    monkeypatch.delenv("SIGNAL_DPO_REFERENCE_SOURCE", raising=False)
    monkeypatch.setenv("SIGNAL_PENDING_SHORTFALL", "short_batch")
    reset_signal_settings()

    calls: list[tuple[str, str]] = []
    for cls in (
        reference_module.FrozenCopyReference,
        reference_module.AdapterDisabledReference,
        reference_module.PrecomputedReference,
    ):
        original = cls.for_pair

        def spy(self: Any, example: Any, tokenizer: Any, _original: Any = original) -> Any:
            calls.append((self.realised, example.prompt_id))
            return _original(self, example, tokenizer)

        monkeypatch.setattr(cls, "for_pair", spy)

    yield {"tmp": tmp_path, "calls": calls}
    reset_settings()
    reset_signal_settings()


def _drive(
    rig: Any, *, reference: str, run_type: str, continue_after: bool = False
) -> tuple[Any, Any]:
    model = tiny(0, train=True)
    acquired = AcquiredModel(module=model, tokenizer=SavingTok(), record=RECORD)
    engine = support_db.migrated_engine(rig["tmp"] / "db")
    rig["engine"] = engine
    with session_for(engine) as session:
        part = fixtures.pairs_part(session, rig["tmp"], pairs=PAIRS)
        submitted: dict[str, Any] = {
            "run_id": RUN,
            "model_source": {"mode": "load", "path": "/data/checkpoints/base"},
            "run_type": run_type,
            "run_configuration": {
                "learning_rate": 1e-3,
                "warmup_steps": 0,
                "batch_size": 2,
                "optimizer_state_precision": "32bit",
            },
            "signal_source": {
                "source": "preference-pairs",
                "batch_size": 2,
                "dpo": {"beta": 0.1, "reference": reference},
            },
            "parts": [{"part_id": str(part["id"]), "kind": "preference_pairs"}],
            "stop_conditions": [{"condition": "step_count", "config": {"total": 2}}],
            "domain": None,
        }
        if run_type == "adapter":
            submitted["adapter"] = {
                "rank": 4,
                "alpha": 8.0,
                "target_modules": ["q_proj"],
                "dropout": 0.0,
            }
        resolved = {
            "parts": {
                "source": "parts",
                "parts": [{"part_id": str(part["id"]), "kind": "preference_pairs"}],
            },
            "seed": 7,
            "domain": None,
        }
        insert_run(
            session,
            RUN,
            run_type=run_type,
            definition_submitted=submitted,
            definition_resolved=resolved,
            definition_sha256="x" * 64,
        )
        session.commit()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tasks, "acquire_for_run", lambda spec: acquired)
            run_driver.drive_recorded_run(
                RUN,
                session=session,
                session_scope=lambda: session_for(engine),
                log_root=rig["tmp"],
                evaluate=lambda step: None,
            )
        row = read_run(session, RUN)
    return row, acquired


def _continue(rig: Any, *, resume_step: int = 1, from_run: str = RUN) -> tuple[Any, Any]:
    """A second attempt of the same run id resuming ``resume_step``, as ``submit_continue``
    leaves it: the row reopened, the acquisition the CHECKPOINT (another starting hash, the
    trained weights), the resume proved. Everything else is the production path."""
    from training import run_state

    trained = tiny(5, train=True)
    record = RECORD.model_copy(update={"starting_weights_sha256": CHECKPOINT_SHA})
    acquired = AcquiredModel(module=trained, tokenizer=SavingTok(), record=record)
    import shutil

    # The first attempt saved step 2; resuming step 1 writes it again, and a save never
    # overwrites (the continue route supersedes the later steps). Take them away.
    for root in ("trainer-state", "checkpoints"):
        for saved in (rig["tmp"] / root).rglob(f"step-{resume_step + 1:06d}"):
            shutil.rmtree(saved)
    engine = rig["engine"]
    rig["calls"].clear()
    with session_for(engine) as session:
        run_state.reopen_for_continue(session, RUN)
        session.commit()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tasks, "acquire_for_run", lambda spec: acquired)
            patch.setattr(
                tasks,
                "verify_checkpoint_source",
                lambda *a, **k: {
                    "resume_from": {"run_id": from_run, "step": resume_step, "name": "ckpt"}
                },
            )
            patch.setattr(tasks, "require_resume_verified", lambda *a, **k: None)
            run_driver.drive_recorded_run(
                RUN,
                session=session,
                session_scope=lambda: session_for(engine),
                log_root=rig["tmp"],
                evaluate=lambda step: None,
            )
        row = read_run(session, RUN)
    return row, acquired


def _terms(rig: Any) -> list[dict[str, Any]]:
    log = rig["tmp"] / "runs" / RUN / "run.jsonl"
    found = []
    for line in log.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        record = entry.get("batch") or {}
        if isinstance(record, dict) and "objective_terms" in record:
            found.append(record["objective_terms"])
    return found


@pytest.mark.parametrize(
    ("reference", "run_type", "realised"),
    [
        ("precomputed", "change", "precomputed"),
        ("frozen_copy", "change", "frozen_copy"),
        ("frozen_copy", "adapter", "adapter_disabled"),
    ],
)
def test_reproduces_N03(rig: Any, reference: str, run_type: str, realised: str) -> None:
    row, _acquired = _drive(rig, reference=reference, run_type=run_type)
    assert row["status"] == "completed", row.get("failure_code")
    assert row["last_step"] == 2
    assert [r for r, _ in rig["calls"]] == [realised] * 4
    assert len({pid for _, pid in rig["calls"]}) == 4, rig["calls"]
    terms = _terms(rig)
    assert len(terms) == 2
    for t in terms:
        assert t["reference_source"] == reference
        assert t["reference_realised"] == realised
        assert t["reference_sha256"] == START_SHA
        assert t["beta"] == 0.1
    if reference == "precomputed":
        path = rig["tmp"] / "runs" / RUN / "reference_logprobs.jsonl"
        header = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        assert header["reference_sha256"] == START_SHA
        assert header["count"] == len(PAIRS)


def test_the_frozen_copy_is_the_starting_weights_not_the_policy(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    seen: list[Any] = []
    original = reference_module.FrozenCopyReference.__init__

    def capture(self: Any, model: Any, **kwargs: Any) -> None:
        seen.append(model)
        original(self, model, **kwargs)

    monkeypatch.setattr(reference_module.FrozenCopyReference, "__init__", capture)
    start = {k: v.detach().clone() for k, v in tiny(0).state_dict().items()}
    _row, acquired = _drive(rig, reference="frozen_copy", run_type="change")
    (frozen,) = seen
    assert frozen is not acquired.module
    assert all(not p.requires_grad for p in frozen.parameters())
    assert all(torch.equal(frozen.state_dict()[k], v) for k, v in start.items())
    assert not all(torch.equal(acquired.module.state_dict()[k], v) for k, v in start.items())


def test_the_copy_is_taken_before_prepare(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """T4: ``get_peft_model`` wraps in place, so the copy must precede ``prepare``. Asserted
    as an order of events on the production path, one copy and one prepare."""
    from training import runtypes

    events: list[str] = []
    real_copy = reference_module.frozen_copy
    real_resolve = runtypes.resolve

    def copy_spy(module: Any) -> Any:
        events.append("copy")
        return real_copy(module)

    def resolve_spy(name: str) -> Any:
        impl = real_resolve(name)

        class Wrapped:
            def __getattr__(self, attr: str) -> Any:
                return getattr(impl, attr)

            def prepare(self, *args: Any, **kwargs: Any) -> Any:
                events.append("prepare")
                return impl.prepare(*args, **kwargs)

        return Wrapped()

    monkeypatch.setattr(reference_module, "frozen_copy", copy_spy)
    monkeypatch.setattr(tasks.runtypes, "resolve", resolve_spy)
    _drive(rig, reference="frozen_copy", run_type="change")
    assert events == ["copy", "prepare"]


class TestTheReferenceOnAContinue:
    """028 review round 1: a continue (same run id, attach-only) resumes from a checkpoint, so
    the acquired weights are step N's. DPO's reference must stay the ORIGINAL start."""

    def test_precomputed_reuses_the_file_and_states_the_original_hash(self, rig: Any) -> None:
        row, _ = _drive(rig, reference="precomputed", run_type="change")
        assert row["status"] == "completed"
        path = rig["tmp"] / "runs" / RUN / "reference_logprobs.jsonl"
        written = path.read_bytes()
        row, _ = _continue(rig)
        assert row["status"] == "completed", (row.get("failure_code"), row.get("failure_detail"))
        assert path.read_bytes() == written, "a continue reuses the file, never recomputes it"
        assert [r for r, _ in rig["calls"]] == ["precomputed"] * 2
        terms = _terms(rig)
        assert terms[-1]["reference_sha256"] == START_SHA

    def test_precomputed_with_the_file_gone_refuses_rather_than_scoring_the_checkpoint(
        self, rig: Any
    ) -> None:
        _drive(rig, reference="precomputed", run_type="change")
        (rig["tmp"] / "runs" / RUN / "reference_logprobs.jsonl").unlink()
        with pytest.raises(Refusal) as caught:
            _continue(rig)
        assert caught.value.code == "dpo_reference_unavailable_on_continue"
        with session_for(rig["engine"]) as session:
            row = read_run(session, RUN)
        assert row["status"] == "failed"
        assert row["failure_code"] == "dpo_reference_unavailable_on_continue"
        assert rig["calls"] == []

    def test_frozen_copy_on_change_refuses_rather_than_copying_step_n(
        self, rig: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _drive(rig, reference="frozen_copy", run_type="change")
        copies: list[Any] = []
        real = reference_module.frozen_copy
        monkeypatch.setattr(reference_module, "frozen_copy", lambda m: copies.append(m) or real(m))
        with pytest.raises(Refusal) as caught:
            _continue(rig)
        assert caught.value.code == "dpo_reference_unavailable_on_continue"
        with session_for(rig["engine"]) as session:
            row = read_run(session, RUN)
        assert row["status"] == "failed"
        assert row["failure_code"] == "dpo_reference_unavailable_on_continue"
        assert copies == [] and rig["calls"] == []


class TestABranchIsANewRun:
    """028 review round 2: a resume naming ANOTHER run id is a branch, a new run whose
    reference is its own start (the checkpoint). It computes and records its own origin."""

    @pytest.mark.parametrize(
        ("reference", "run_type", "realised"),
        [
            ("precomputed", "change", "precomputed"),
            ("frozen_copy", "change", "frozen_copy"),
            ("frozen_copy", "adapter", "adapter_disabled"),
        ],
    )
    def test_a_branch_binds_its_own_start(
        self, rig: Any, reference: str, run_type: str, realised: str
    ) -> None:
        _drive(rig, reference=reference, run_type=run_type)
        log_dir = rig["tmp"] / "runs" / RUN
        for name in ("reference_logprobs.jsonl", "reference_origin.json"):
            (log_dir / name).unlink(missing_ok=True)
        row, _ = _continue(rig, from_run="run-parent")
        assert row["status"] == "completed", (row.get("failure_code"), row.get("failure_detail"))
        assert [r for r, _ in rig["calls"]] == [realised] * 2
        origin = json.loads((log_dir / "reference_origin.json").read_text(encoding="utf-8"))
        assert origin["reference_sha256"] == CHECKPOINT_SHA
        assert _terms(rig)[-1]["reference_sha256"] == CHECKPOINT_SHA
        if reference == "precomputed":
            header = json.loads(
                (log_dir / "reference_logprobs.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            assert header["reference_sha256"] == CHECKPOINT_SHA
