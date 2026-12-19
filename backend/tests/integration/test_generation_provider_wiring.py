"""FR-028.5 (N-05): a recorded generating run reaches the in-process provider.

``run_driver._resolve_source`` built ``RunContext`` with no provider, so ``reward`` and
``self-generation`` refused ``generation_provider_not_configured`` in every production run.
The context is built before acquisition (T7), so the provider is ``registry.deferred``,
resolved at each call against the handle ``tasks.drive_run`` binds with the real
``bind_acquired_model``.

Driven through ``run_driver.drive_recorded_run`` from a recorded definition, with no
``batch_source`` injected. Faked: acquisition (a tiny model with a spy on ``generate``), the
optimizer, the objective's arithmetic and the judge's HTTP server. Not faked: the driver,
the source registry, the sources, the provider registry and the handle.

**Control:** delete ``provider=`` in ``_resolve_source`` and both tests refuse
``generation_provider_not_configured``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from core.config import Settings, reset_settings
from providers import registry as provider_registry
from services.selectors import provider_port
from services.selectors.settings import reset_selector_settings
from tests.support import db as support_db
from tests.support import fake_schedule
from tests.support import signal_fixtures as fixtures
from tests.support.enh018 import tiny
from tests.support.generation_fakes import TensorTok
from tests.support.jobs import insert_run
from tests.support.selector_stubs import StubJudgeServer, StubProviderResolver, judge_config
from training import run_driver, tasks, trainer_state
from training.acquisition.base import AcquiredModel, AcquisitionMode, AcquisitionRecord, SourceKind
from training.optimizer import OptimizerIdentity
from training.signals.settings import reset_signal_settings

RECORD = AcquisitionRecord(
    mode=AcquisitionMode.LOAD,
    source_kind=SourceKind.LOCAL_DIR,
    source_path="/data/checkpoints/base",
    starting_weights_sha256="a" * 64,
    base_model="local:base@abcdef0123456789",
    parent=None,
    param_count=1000,
)


class Loss:
    def backward(self) -> None:
        pass

    def detach(self) -> Loss:
        return self

    def item(self) -> float:
        return 0.5


class Objectives:
    """Accepts any batch: the objective's arithmetic is another builder's; this file is
    about the batch reaching a step at all."""

    def __init__(self) -> None:
        self.batches: list[Any] = []

    def get(self, name: str) -> Any:
        outer = self

        class One:
            def __init__(self) -> None:
                self.name = name

            def loss(self, model: Any, batch: Any) -> Loss:
                outer.batches.append(batch)
                return Loss()

        return One()


class Optimizer:
    param_groups: ClassVar[list[dict[str, Any]]] = [{"lr": 1e-5, "params": []}]

    def step(self) -> None:
        pass

    def zero_grad(self, **_: Any) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {}


class FakeTorch:
    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False

    @staticmethod
    def get_rng_state() -> str:
        return "rng"

    @staticmethod
    def save(obj: Any, path: Path) -> None:
        Path(path).write_text(json.dumps(obj, default=str))

    @staticmethod
    def load(path: Path, **_: Any) -> Any:
        return json.loads(Path(path).read_text())


class Judge(StubJudgeServer):
    def handler(self, request: Any) -> Any:
        self.reply = "SCORE: 0.70\nREASON: ok"
        return super().handler(request)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    for d in ("states", "checkpoints", "runs"):
        (tmp_path / d).mkdir()
    monkeypatch.setattr(
        "core.config._settings",
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            trainer_state_root=tmp_path / "states",
            checkpoint_root=tmp_path / "checkpoints",
        ),
    )
    monkeypatch.setenv("SIGNAL_PENDING_SHORTFALL", "short_batch")
    monkeypatch.setenv("SIGNAL_SFT_MASKING_POLICY", "completion_only")
    monkeypatch.setenv("JUDGE_PROMPT_TEMPLATE", "Grade.\nQ: {prompt}\nA: {completion}")
    monkeypatch.setenv("JUDGE_PROVIDER_BASE_URL", "http://judge.test:8000")
    monkeypatch.setenv("JUDGE_PROVIDER_MODEL", "judge-7b")
    reset_signal_settings()
    reset_selector_settings()
    provider_registry.bind_model_handle(None)

    calls: list[dict[str, Any]] = []
    module = tiny(seed=2)
    real_generate = module.generate

    def spy(**kwargs: Any) -> Any:
        calls.append({k: kwargs[k] for k in ("max_new_tokens", "do_sample", "temperature")})
        return real_generate(**kwargs)

    module.generate = spy  # type: ignore[method-assign]
    monkeypatch.setattr(
        tasks, "acquire_for_run", lambda spec: AcquiredModel(module, TensorTok(), RECORD)
    )
    monkeypatch.setattr(trainer_state, "_torch", lambda: FakeTorch)
    monkeypatch.setattr(
        tasks.optimizer_module,
        "build",
        lambda m, cfg, state="fresh", **_: (
            Optimizer(),
            OptimizerIdentity(
                name=cfg.optimizer_name(), state=state, config_hash=cfg.config_hash()
            ),
        ),
    )
    monkeypatch.setattr(tasks.optimizer_module, "warmup_scheduler", fake_schedule.constant)
    engine = support_db.migrated_engine(tmp_path / "db")
    yield {"engine": engine, "tmp": tmp_path, "calls": calls}
    provider_port.bind_provider_resolver(None)
    provider_registry.bind_model_handle(None)
    reset_signal_settings()
    reset_selector_settings()
    reset_settings()


def _run(rig: Any, run_id: str, signal_source: dict[str, Any]) -> Objectives:
    objectives = Objectives()
    with support_db.session_for(rig["engine"]) as session:
        part = fixtures.prompt_part(session, rig["tmp"], prompts=["q1", "q2"])
        submitted = {
            "run_id": run_id,
            "model_source": {"mode": "load", "path": "/data/checkpoints/base"},
            "run_type": "change",
            "run_configuration": {"learning_rate": 1e-5, "warmup_steps": 0, "batch_size": 2},
            "signal_source": {**signal_source, "config_source": "inline"},
            "parts": [{"part_id": str(part["id"]), "kind": "prompt_set"}],
            "stop_conditions": [{"condition": "step_count", "config": {"total": 1}}],
            "domain": None,
        }
        insert_run(
            session,
            run_id,
            status="running",
            definition_submitted=submitted,
            definition_resolved={
                "parts": {
                    "source": "parts",
                    "parts": [{"part_id": str(part["id"]), "kind": "prompt_set"}],
                },
                "seed": 7,
                "domain": None,
            },
            definition_sha256="x" * 64,
        )
        session.commit()
        result = run_driver.drive_recorded_run(
            run_id,
            session=session,
            session_scope=lambda: support_db.session_for(rig["engine"]),
            max_steps=1,
            log_root=rig["tmp"] / "runs",
            trainer_state_root=rig["tmp"] / "states",
            objectives=objectives,
            evaluate=lambda step: None,
        )
    assert result["status"] == "completed", result
    return objectives


def test_reproduces_N05(rig: Any) -> None:
    """A recorded ``reward`` run and a ``self-generation`` run each complete a step."""
    provider_port.bind_provider_resolver(StubProviderResolver(Judge().provider()))
    rewarded = _run(
        rig,
        "run-reward",
        {
            "source": "reward",
            "grader": judge_config(threshold=0.5),
            "group_size": 2,
            "groups_per_batch": 2,
            "params": {"temperature": 1.0, "max_tokens": 4},
        },
    )
    # One window of four prompts (2 groups x 2), one module.generate per prompt.
    assert rig["calls"] == [{"max_new_tokens": 4, "do_sample": True, "temperature": 1.0}] * 4
    assert len(rewarded.batches) == 1
    assert rewarded.batches[0].record["source"] == "reward"
    assert rewarded.batches[0].record["resolved_model"].startswith("in_process:")

    rig["calls"].clear()
    generated = _run(
        rig,
        "run-selfgen",
        {
            "source": "self-generation",
            "selector": fixtures.rule_selector(),
            "batch_size": 2,
            "params": {"max_tokens": 3},
        },
    )
    assert rig["calls"] == [{"max_new_tokens": 3, "do_sample": False, "temperature": None}] * 2
    assert len(generated.batches) == 1
    assert generated.batches[0].record["source"] == "self-generation"
