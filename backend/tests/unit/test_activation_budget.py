"""Operator decision 2026-12-20, "Measure, then refit": the ``max_tokens`` bound, the activation
formula, and the measured peak GPU memory - each asserted through its production path.

* The formula's numbers and its weight-ratio fallback (``training.activation_budget``), through
  both estimators the guard uses.
* ``max_tokens`` stays out of the config hash when unset (every recorded hash is unchanged).
* Truncation in ``training.objectives.tokenize`` under ``sequence_bound``.
* The WIRING: the real ``drive_recorded_run`` runs ``drive_run`` inside the run's bound and
  writes the measured peak onto the row (spy on ``tasks.drive_run``, fake ``torch.cuda``), and
  the mounted ``GET /runs/{id}`` serves it.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from core.canonical import sha256_of
from core.errors import Refusal
from tests.support.jobs import insert_run, memory_engine, session_for
from training import activation_budget, run_driver, tasks
from training.objectives import tokenize
from training.run_config import RunConfig
from training.runtypes import adapter_budget
from training.runtypes.adapters.config import AdapterConfigIn

GIB = 1024**3

#: Llama-3.1-8B's shape, as its config.json states it.
LLAMA_8B: dict[str, Any] = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "vocab_size": 128256,
    "intermediate_size": 14336,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "tie_word_embeddings": False,
}
LORA_QV = AdapterConfigIn.model_construct(
    rank=8, alpha=16.0, target_modules=("q_proj", "v_proj"), dropout=0.0
)
CLAIMABLE_3090_GIB = 20.8


def _cfg(max_tokens: int | None, batch_size: int = 1) -> RunConfig:
    return RunConfig(
        learning_rate=1e-4, warmup_steps=0, batch_size=batch_size, max_tokens=max_tokens
    )


class TestTheFormula:
    def test_checkpointed_range_is_the_coefficient_times_the_unit_plus_logits(self) -> None:
        got = activation_budget.estimate(
            architecture_config=LLAMA_8B,
            max_tokens=512,
            batch_size=2,
            weights_bytes=1,
            dtype_bytes=2,
        )
        unit = 32 * 4096 * 512 * 2 * 2
        logits = 128256 * 512 * 2 * 4
        assert got.basis == "formula" and got.gradient_checkpointing is True
        assert got.low_bytes == int(2.0 * unit + 2 * logits)
        assert got.high_bytes == int(16.31 * unit + 4 * logits)

    def test_without_checkpointing_the_full_coefficient_prices_it(self) -> None:
        on = activation_budget.estimate(
            architecture_config=LLAMA_8B,
            max_tokens=512,
            batch_size=1,
            weights_bytes=1,
            dtype_bytes=2,
            gradient_checkpointing=True,
        )
        off = activation_budget.estimate(
            architecture_config=LLAMA_8B,
            max_tokens=512,
            batch_size=1,
            weights_bytes=1,
            dtype_bytes=2,
            gradient_checkpointing=False,
        )
        unit = 32 * 4096 * 512 * 2
        logits = 128256 * 512 * 4
        assert off.high_bytes == int(34.0 * unit + 4 * logits)
        assert off.high_bytes > on.high_bytes

    def test_no_max_tokens_falls_back_to_the_weight_ratio_and_says_so(self) -> None:
        got = activation_budget.estimate(
            architecture_config=LLAMA_8B,
            max_tokens=None,
            batch_size=2,
            weights_bytes=1000,
            dtype_bytes=2,
        )
        assert got.basis == "weight_ratio"
        assert (got.low_bytes, got.high_bytes) == (800, 2500)


class TestTheLlama8bAdapterRun:
    """The run that motivated the decision: LoRA r8 q/v on Llama-3.1-8B, batch 1, a 3090."""

    # 1024 fitted under the provisional C_high 6.0; under the 2026-12-22 refit (16.31) its
    # high end is 21.06 GiB against 20.8 claimable, so it refuses.
    @pytest.mark.parametrize(
        ("max_tokens", "fits"), [(None, False), (512, True), (1024, False), (2048, False)]
    )
    def test_the_estimate_and_whether_it_fits(self, max_tokens: int | None, fits: bool) -> None:
        record = adapter_budget.estimate(
            cfg=_cfg(max_tokens), adapter=LORA_QV, architecture_config=LLAMA_8B
        ).as_record()
        assert record["activation_basis"] == ("weight_ratio" if max_tokens is None else "formula")
        assert record["max_tokens"] == max_tokens
        assert (record["total_gib_high"] <= CLAIMABLE_3090_GIB) is fits, record

    def test_the_full_parameter_estimator_uses_the_formula_too(self) -> None:
        from training.acquisition.base import AcquisitionSpec
        from training.budget_guard import estimate

        spec = AcquisitionSpec(mode="create", config=LLAMA_8B)  # type: ignore[call-arg]
        with_bound = estimate(spec, _cfg(512)).as_record()
        without = estimate(spec, _cfg(None)).as_record()
        assert with_bound["activation_basis"] == "formula"
        assert without["activation_basis"] == "weight_ratio"
        assert with_bound["activations_gib_high"] < without["activations_gib_high"]


class TestTheConfigHash:
    def test_an_unset_bound_leaves_every_recorded_hash_unchanged(self) -> None:
        cfg = _cfg(None)
        dump = cfg.model_dump(mode="json")
        dump.pop("max_tokens")
        assert cfg.config_hash() == sha256_of(dump)

    def test_a_set_bound_is_a_different_run(self) -> None:
        assert _cfg(512).config_hash() != _cfg(None).config_hash()
        assert _cfg(512).config_hash() != _cfg(1024).config_hash()


class _Tok:
    """One token per character: ids are the characters' code points."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


class TestTruncation:
    def test_unbounded_rows_are_untouched(self) -> None:
        ids, _labels = tokenize.encode_example(_Tok(), "abcd", "xyz", policy="completion_only")
        assert len(ids) == 7

    def test_the_prompt_is_cut_from_the_left_first(self) -> None:
        with tokenize.sequence_bound(5):
            ids, labels = tokenize.encode_example(_Tok(), "abcdef", "xyz", policy="completion_only")
        assert ids == [ord(c) for c in "efxyz"]
        assert labels == [tokenize.IGNORE_INDEX] * 2 + [ord(c) for c in "xyz"]

    def test_a_completion_longer_than_the_bound_keeps_one_prompt_token_then_cuts_the_end(
        self,
    ) -> None:
        with tokenize.sequence_bound(3):
            ids, _ = tokenize.encode_example(_Tok(), "ab", "wxyz", policy="completion_only")
        assert ids == [ord(c) for c in "bwx"]

    def test_a_cut_that_leaves_no_label_is_refused(self) -> None:
        with tokenize.sequence_bound(2), pytest.raises(Refusal) as caught:
            tokenize.truncate([1, 2, 3], [tokenize.IGNORE_INDEX] * 2 + [3])
        assert caught.value.code == "example_truncated_to_no_target"

    def test_the_bound_ends_with_its_block(self) -> None:
        with tokenize.sequence_bound(4):
            assert tokenize.current_sequence_bound() == 4
        assert tokenize.current_sequence_bound() is None


# ------------------------------------------------------------------------------ the wiring

RUN = "run-actbudget"
DEFINITION: dict[str, Any] = {
    "run_id": RUN,
    "model_source": {"mode": "load", "path": "/data/checkpoints/base"},
    "run_type": "change",
    "run_configuration": {
        "learning_rate": 1e-5,
        "warmup_steps": 2,
        "batch_size": 2,
        "gradient_accumulation": 1,
        "max_tokens": 777,
    },
    "signal_source": {"source": "corpus"},
    "parts": [{"part_id": "part-1", "kind": "corpus"}],
    "cadences": {"test_every": 2, "retention_every": 1, "save_every": 10},
    "stop_conditions": [{"condition": "step_count", "config": {"total": 1}}],
    "domain": "legal",
    "gpu_request": "auto",
}


class _FakeCuda:
    def __init__(self) -> None:
        self.resets: list[int] = []
        self.peak = 0

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def device_count(self) -> int:
        return 2

    def reset_peak_memory_stats(self, index: int) -> None:
        self.resets.append(index)
        self.peak = 0

    def max_memory_allocated(self, index: int) -> int:
        return self.peak if index == 0 else 0

    def max_memory_reserved(self, index: int) -> int:
        return self.peak + 1000 if index == 0 else 0


@pytest.fixture
def cuda(monkeypatch: pytest.MonkeyPatch) -> _FakeCuda:
    fake = _FakeCuda()
    fake.peak = 999  # a previous run's peak, which the reset must clear
    torch = types.SimpleNamespace(cuda=fake)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return fake


def test_the_run_trains_inside_its_bound_and_records_its_peak(
    monkeypatch: pytest.MonkeyPatch, cuda: _FakeCuda, tmp_path: Path
) -> None:
    seen: list[int | None] = []

    def drive_run(**kwargs: Any) -> tasks.RunResult:
        seen.append(tokenize.current_sequence_bound())
        cuda.peak = 12_345  # this run's allocations
        return tasks.RunResult(
            run_id=kwargs["run_id"],
            steps_completed=1,
            last_step=1,
            acquisition={},
            trainer_states=[],
            checkpoints=[],
            stopped_because="step_count",
        )

    monkeypatch.setattr(tasks, "drive_run", drive_run)
    engine = memory_engine()
    with session_for(engine) as session:
        insert_run(
            session,
            RUN,
            status="pending",
            definition_submitted=dict(DEFINITION),
            definition_resolved={"domain": "legal", "seed": 1},
            definition_sha256="c" * 64,
        )
        session.commit()
        run_driver.drive_recorded_run(
            RUN, session=session, batch_source=object(), log_root=tmp_path
        )

    assert seen == [777], "drive_run must run inside the run's max_tokens bound"
    assert cuda.resets == [0, 1], "the peak counters are zeroed on every card at run start"
    with session_for(engine) as session:
        from workers.run_record import RUNS

        row = session.execute(
            sa.select(RUNS.c.peak_memory_allocated_bytes, RUNS.c.peak_memory_reserved_bytes).where(
                RUNS.c.id == RUN
            )
        ).one()
    assert tuple(row) == (12_345, 13_345)


def test_a_failed_run_still_records_its_peak(
    monkeypatch: pytest.MonkeyPatch, cuda: _FakeCuda, tmp_path: Path
) -> None:
    def drive_run(**kwargs: Any) -> tasks.RunResult:
        cuda.peak = 4242
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(tasks, "drive_run", drive_run)
    engine = memory_engine()
    with session_for(engine) as session:
        insert_run(
            session,
            RUN,
            status="pending",
            definition_submitted=dict(DEFINITION),
            definition_resolved={"domain": "legal", "seed": 1},
            definition_sha256="c" * 64,
        )
        session.commit()
        with pytest.raises(RuntimeError):
            run_driver.drive_recorded_run(
                RUN, session=session, batch_source=object(), log_root=tmp_path
            )
    with session_for(engine) as session:
        from workers.run_record import RUNS

        peak = session.execute(
            sa.select(RUNS.c.peak_memory_allocated_bytes).where(RUNS.c.id == RUN)
        ).scalar_one()
    assert peak == 4242


def _one_session(engine: Any) -> Iterator[Session]:
    with session_for(engine) as session:
        yield session


def test_get_run_serves_the_peak(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from api import health as health_module
    from api.app import create_app
    from api.deps import session_dependency
    from core.config import Settings, reset_settings
    from workers.run_record import RUNS

    monkeypatch.setattr(
        "core.config._settings",
        Settings(_env_file=None, checkpoint_root=tmp_path, parts_root=tmp_path),  # type: ignore[call-arg]
    )
    engine = memory_engine()
    with session_for(engine) as session:
        insert_run(session, "run-measured", status="completed")
        insert_run(session, "run-unmeasured", status="completed")
        session.execute(
            sa.update(RUNS)
            .where(RUNS.c.id == "run-measured")
            .values(peak_memory_allocated_bytes=3 * GIB, peak_memory_reserved_bytes=4 * GIB)
        )
    app = create_app()
    for name in ("postgres", "redis"):
        monkeypatch.setitem(
            health_module.DEPENDENCY_PROBES, name, lambda: {"status": "ok", "detail": None}
        )
    app.dependency_overrides[session_dependency] = lambda: (yield from _one_session(engine))
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            measured = client.get("/api/v1/runs/run-measured").json()
            unmeasured = client.get("/api/v1/runs/run-unmeasured").json()
    finally:
        app.dependency_overrides.clear()
        reset_settings()
    assert measured["peak_memory"] == {
        "allocated_bytes": 3 * GIB,
        "reserved_bytes": 4 * GIB,
        "allocated_gib": 3.0,
        "reserved_gib": 4.0,
    }
    assert unmeasured["peak_memory"] is None


def test_the_refit_script_recovers_the_coefficient_it_is_given() -> None:
    """A peak built from a known C reads back as that C (the script's arithmetic)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    try:
        import refit_activation_coefficient as refit
    finally:
        sys.path.pop(0)
    cfg = _cfg(512)
    fixed = adapter_budget.estimate(
        cfg=cfg, adapter=LORA_QV, architecture_config=LLAMA_8B
    ).fixed_bytes
    unit = 32 * 4096 * 512 * 1 * 2
    logits = 128256 * 512 * 1 * 4
    peak = int(fixed + 3.5 * unit + 4 * logits)
    definition = {
        "run_type": "adapter",
        "run_configuration": {
            "learning_rate": 1e-4,
            "warmup_steps": 0,
            "batch_size": 1,
            "max_tokens": 512,
        },
        "model_source": {},
        "adapter": {},
    }
    monkey = pytest.MonkeyPatch()
    monkey.setattr("training.runtypes.adapters.config.validate", lambda _a: LORA_QV)
    try:
        implied = refit.implied_coefficient(
            "r", definition, peak, architecture_for=lambda _s: LLAMA_8B
        )
    finally:
        monkey.undo()
    assert implied.coefficient == pytest.approx(3.5, abs=1e-6)
    assert refit.recommend([implied]) == pytest.approx(3.5 * refit.MARGIN, abs=1e-6)
