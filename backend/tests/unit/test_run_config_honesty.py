"""What the run configuration says is what the run does (FR-028.13, N-02; FTID §7, T6).

Three refusals (accumulation at submit, accumulation at continue, a source batch size that
disagrees with the run's), the weight decay the optimizer actually uses, and the legacy hash
that keeps a pre-028 checkpoint's recorded ``config_hash`` comparable.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
import torch

from core.canonical import sha256_of
from core.errors import Refusal
from training import optimizer as optimizer_module
from training.run_config import RunConfig, source_batch_size

BASE: dict[str, Any] = {"learning_rate": 1e-4, "warmup_steps": 0, "batch_size": 4}


class TestAccumulationIsRefused:
    def test_gradient_accumulation_above_one_refuses_by_name(self) -> None:
        with pytest.raises(Refusal) as caught:
            RunConfig(**BASE, gradient_accumulation=4)
        assert caught.value.code == "gradient_accumulation_not_supported"

    def test_one_is_accepted(self) -> None:
        assert RunConfig(**BASE, gradient_accumulation=1).effective_batch_size == 4

    def test_the_submit_route_refuses_it(self) -> None:
        from api.v1.endpoints.runs_acquisition import RunSubmit

        request = RunSubmit(path="/x", **BASE, gradient_accumulation=2)
        with pytest.raises(Refusal) as caught:
            request.to_config()
        assert caught.value.code == "gradient_accumulation_not_supported"

    def test_a_recorded_definition_refuses_at_continue(self) -> None:
        """The worker rebuilds the config from the recorded definition (run_driver), so an old
        definition carrying accumulation refuses there too, not only at a new submit."""
        from services.run_definition import _budget_inputs

        class Definition:
            model_source: ClassVar[dict[str, Any]] = {"mode": "load", "path": "/x"}
            gpu_request = None
            run_configuration: ClassVar[dict[str, Any]] = {**BASE, "gradient_accumulation": 4}

            def resolve_seed(self) -> None:
                return None

        from training.acquisition.base import AcquisitionSpec

        with pytest.raises(Refusal) as caught:
            _budget_inputs(Definition(), AcquisitionSpec, RunConfig)  # type: ignore[arg-type]
        assert caught.value.code == "gradient_accumulation_not_supported"


class TestBatchSizeAgrees:
    def test_the_source_defaults_to_the_runs_batch_size(self) -> None:
        assert source_batch_size({"batch_size": 6}, {"source": "corpus"}) == 6

    def test_both_given_and_equal_is_accepted(self) -> None:
        assert source_batch_size({"batch_size": 6}, {"source": "corpus", "batch_size": 6}) == 6

    def test_both_given_and_different_refuses(self) -> None:
        with pytest.raises(Refusal) as caught:
            source_batch_size({"batch_size": 6}, {"source": "corpus", "batch_size": 8})
        assert caught.value.code == "batch_size_mismatch"
        assert caught.value.details["run_configuration"] == 6
        assert caught.value.details["signal_source"] == 8

    def test_the_driver_builds_the_source_with_the_runs_batch_size(self) -> None:
        from training.run_driver import source_block

        class Definition:
            signal_source: ClassVar[dict[str, Any]] = {
                "source": "corpus",
                "parts": [{"part_id": "p"}],
            }
            run_configuration: ClassVar[dict[str, Any]] = {**BASE, "batch_size": 3}
            parts: ClassVar[list[Any]] = []

        assert source_block(Definition(), {})["batch_size"] == 3  # type: ignore[arg-type]


class TestWeightDecayIsRecordedAndUsed:
    def test_the_default_is_the_library_value_that_was_always_in_force(self) -> None:
        assert RunConfig(**BASE).weight_decay == 0.01

    def test_the_optimizer_uses_the_field(self) -> None:
        model = torch.nn.Linear(2, 2)
        model.gradient_checkpointing_enable = lambda: None  # type: ignore[assignment]
        cfg = RunConfig(**BASE, weight_decay=0.2, optimizer_state_precision="32bit")
        optimizer, _ = optimizer_module.build(model, cfg)
        assert [g["weight_decay"] for g in optimizer.param_groups] == [0.2]

    def test_the_8bit_optimizer_is_handed_the_field(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[dict[str, Any]] = []

        class AdamW8bit:
            def __init__(self, params: Any, **kwargs: Any) -> None:
                seen.append(kwargs)
                self.param_groups = [{"params": list(params), **kwargs}]

        import sys
        import types

        fake = types.ModuleType("bitsandbytes.optim.adamw")
        fake.AdamW8bit = AdamW8bit  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "bitsandbytes.optim.adamw", fake)
        cfg = RunConfig(**BASE, weight_decay=0.3)
        optimizer_module._adamw_8bit([torch.nn.Parameter(torch.zeros(1))], cfg)
        assert seen == [{"lr": cfg.learning_rate, "weight_decay": 0.3}]

    def test_the_hash_changes_with_it(self) -> None:
        assert RunConfig(**BASE, weight_decay=0.0).config_hash() != RunConfig(**BASE).config_hash()

    def test_a_pre_028_recorded_hash_matches_by_the_legacy_form(self) -> None:
        """T6: the hash a pre-028 manifest recorded is the dump without ``weight_decay``."""
        cfg = RunConfig(**BASE)
        recorded = sha256_of(
            # Neither field existed then (max_tokens: 2026-12-20, left out while unset).
            {
                k: v
                for k, v in cfg.model_dump(mode="json").items()
                if k not in ("weight_decay", "max_tokens")
            }
        )
        assert cfg.config_hash(legacy=True) == recorded
        assert cfg.config_hash() != recorded

    def test_the_continue_does_not_report_a_change_for_a_legacy_hash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Wired where the continue compares it: ``tasks.verify_checkpoint_source`` hands the
        legacy form on, and the plan treats it as the same configuration."""
        from training import tasks

        seen: list[dict[str, Any]] = []

        def _preflight(spec: Any, **kwargs: Any) -> None:
            seen.append(kwargs)

        from services import acquisition

        monkeypatch.setattr(acquisition, "preflight_checkpoint_source", _preflight)
        cfg = RunConfig(**BASE)
        tasks.verify_checkpoint_source(object(), cfg=cfg, run_id="r")  # type: ignore[arg-type]
        assert len(seen) == 1
        assert seen[0]["configured_config_hash"] == cfg.config_hash()
        assert seen[0]["legacy_config_hash"] == cfg.config_hash(legacy=True)

    def test_a_non_default_decay_has_no_legacy_equivalent(self) -> None:
        """Pre-028 runs all ran at 0.01, so a different decay is a real change."""
        assert RunConfig(**BASE, weight_decay=0.0).legacy_equivalent_hash() is None
        assert RunConfig(**BASE).legacy_equivalent_hash() == RunConfig(**BASE).config_hash(
            legacy=True
        )
