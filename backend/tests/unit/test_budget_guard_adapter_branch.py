"""R-02.42's adapter branch: *"which is why adapters fit where full-parameter does not."*

**FR-008.12.** The base term stays; gradients, the FP32 master copy and the optimizer states
cover **the adapter**. Pure arithmetic, so all of this runs with no card and no ML stack
(ADR-023) - which is also the property that lets R-02.42's estimator be pulled forward as a
scheduling decision rather than a refactor.

## The guard binding (FR-008.12, fixed 2026-12-20)

Until 2026-12-20 ``guard_for`` built F1's full-parameter guard for every run type, so an 8B
LoRA run was refused at a full fine-tune's 80-94 GiB. :class:`TestTheGuardPricesAnAdapterRun`
pins the binding at both lines that carry it: ``guard_for`` choosing the adapter estimate,
and the run-definition validator passing the adapter configuration to it.
"""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from tests.support.test_adapter_doubles import adapter_config
from training import budget_guard
from training.run_config import RunConfig
from training.runtypes import adapter_budget

GIB = 1024**3

#: LFM2 1.2B's shape, close enough for BRD-02 section 6's worked example: 2.4 GB of FP16
#: weights means ~1.2e9 parameters.
LFM2_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 65536,
    "tie_word_embeddings": True,
}


def cfg(**overrides: Any) -> RunConfig:
    values: dict[str, Any] = {"learning_rate": 1e-4, "warmup_steps": 10, "batch_size": 1}
    values.update(overrides)
    return RunConfig(**values)


def adapter_estimate(**overrides: Any) -> adapter_budget.AdapterBudgetEstimate:
    values: dict[str, Any] = {
        "cfg": cfg(),
        "adapter": adapter_config(rank=8, alpha=16.0, target_modules=("q_proj", "v_proj")),
        "architecture_config": LFM2_CONFIG,
    }
    values.update(overrides)
    return adapter_budget.estimate(**values)


class TestTheAdapterSizedTermsAreTheWholePoint:
    def test_gradients_master_and_optimizer_cover_the_ADAPTER_not_the_base(self) -> None:
        estimate = adapter_estimate()
        assert estimate.gradient_bytes == estimate.adapter_param_count * 2
        assert estimate.master_bytes == estimate.adapter_param_count * 4
        assert estimate.optimizer_state_bytes == estimate.adapter_param_count * 2

    def test_the_BASE_term_stays_because_on_a_shared_card_it_decides(self) -> None:
        estimate = adapter_estimate()
        assert estimate.weights_bytes == estimate.base_param_count * 2
        assert estimate.weights_bytes > estimate.fixed_bytes / 2

    def test_an_adapter_run_is_MUCH_cheaper_than_the_full_parameter_one(self) -> None:
        """*"The adapter path is the cheapest run type, not the dearest."* Asserted, because
        people get it backwards and then budget it as the expensive one."""
        from training.acquisition.base import AcquisitionMode, AcquisitionSpec

        full = budget_guard.estimate(
            AcquisitionSpec(mode=AcquisitionMode.CREATE, config=LFM2_CONFIG), cfg()
        )
        adapter = adapter_estimate()
        assert adapter.total_high_bytes < full.total_high_bytes
        # The three parameter-proportional terms collapse; only the base and the
        # activations remain, so the saving is most of the fixed footprint.
        assert adapter.fixed_bytes < full.fixed_bytes / 3

    def test_an_adapter_fits_on_one_24GB_card_where_full_parameter_is_tight(self) -> None:
        """R-02.42's last sentence, as arithmetic rather than as prose."""
        adapter = adapter_estimate(cfg=cfg(batch_size=2))
        assert adapter.total_high_bytes < 12 * GIB

    def test_the_activations_are_UNCHANGED_because_the_pass_is_through_the_base(self) -> None:
        from training.acquisition.base import AcquisitionMode, AcquisitionSpec

        full = budget_guard.estimate(
            AcquisitionSpec(mode=AcquisitionMode.CREATE, config=LFM2_CONFIG), cfg()
        )
        adapter = adapter_estimate()
        assert adapter.activation_low_bytes == full.activation_low_bytes
        assert adapter.activation_high_bytes == full.activation_high_bytes

    def test_a_32_bit_optimizer_costs_four_times_the_adapters_state(self) -> None:
        eight = adapter_estimate()
        thirty_two = adapter_estimate(cfg=cfg(optimizer_state_precision="32bit"))
        assert thirty_two.optimizer_state_bytes == 4 * eight.optimizer_state_bytes


class TestTheAdapterParameterFigureIsABoundAndSaysSo:
    def test_an_estimate_from_a_config_alone_is_labelled_a_bound(self) -> None:
        """ADR-012: every number names its scale and sample, and a bound is a different
        kind of number from a count."""
        assert adapter_estimate().adapter_param_basis == "bound"

    def test_a_supplied_realised_count_is_labelled_a_count(self) -> None:
        estimate = adapter_estimate(adapter_param_count=3_000_000)
        assert estimate.adapter_param_basis == "count"
        assert estimate.adapter_param_count == 3_000_000

    def test_the_bound_is_CONSERVATIVE_rather_than_exact(self) -> None:
        """Every targeted module is assumed to be the architecture's widest linear. That
        over-counts a run targeting only ``q_proj``, deliberately and in the safe
        direction."""
        exact_q_proj = 8 * (2048 + 2048) * 16  # rank * (in + out) * layers
        bound = adapter_budget.adapter_parameter_bound(
            LFM2_CONFIG, adapter_config(rank=8, alpha=16.0, target_modules=("q_proj",))
        )
        assert bound > exact_q_proj

    def test_the_bound_grows_with_rank_and_with_the_number_of_target_modules(self) -> None:
        one = adapter_budget.adapter_parameter_bound(
            LFM2_CONFIG, adapter_config(rank=8, alpha=16.0, target_modules=("q_proj",))
        )
        two = adapter_budget.adapter_parameter_bound(
            LFM2_CONFIG, adapter_config(rank=8, alpha=16.0, target_modules=("q_proj", "v_proj"))
        )
        rank_sixteen = adapter_budget.adapter_parameter_bound(
            LFM2_CONFIG, adapter_config(rank=16, alpha=32.0, target_modules=("q_proj",))
        )
        assert two == 2 * one
        assert rank_sixteen == 2 * one

    def test_the_bound_counts_BOTH_lora_matrices_and_not_twice(self) -> None:
        """``rank * (in + out)`` is A and B together. Doubling it again would inflate every
        adapter budget by 2x - in the safe direction, and therefore silently."""
        bound = adapter_budget.adapter_parameter_bound(
            {"hidden_size": 100, "num_hidden_layers": 1, "intermediate_size": 100},
            adapter_config(rank=4, alpha=8.0, target_modules=("q_proj",)),
        )
        assert bound == 4 * (100 + 100)

    @pytest.mark.parametrize("missing", ["hidden_size", "num_hidden_layers"])
    def test_a_config_missing_a_dimension_REFUSES_rather_than_guessing(self, missing: str) -> None:
        """A guessed dimension produces a confident estimate of a model that does not
        exist (ADR-018)."""
        config = {k: v for k, v in LFM2_CONFIG.items() if k != missing}
        with pytest.raises(Refusal) as caught:
            adapter_budget.adapter_parameter_bound(
                config, adapter_config(rank=8, alpha=16.0, target_modules=("q_proj",))
            )
        assert caught.value.code == "architecture_config_invalid"


class TestExactlyOneBaseInput:
    """FR-008.10, E-5. **A guard that cannot estimate must not permit.**"""

    def test_BOTH_inputs_is_refused_as_ambiguous(self) -> None:
        with pytest.raises(Refusal) as caught:
            adapter_estimate(base_param_count=1_200_000_000)
        assert caught.value.code == "budget_spec_ambiguous"

    def test_NEITHER_input_is_refused_and_NOT_passed(self) -> None:
        with pytest.raises(Refusal) as caught:
            adapter_estimate(architecture_config=None)
        assert caught.value.code == "budget_spec_incomplete"
        assert "cannot be estimated is refused" in caught.value.message

    def test_a_parameter_count_with_no_adapter_count_is_refused(self) -> None:
        """The adapter's size depends on each targeted module's shape, which a base
        parameter count does not describe. Refusing rather than bounding it from a number
        that cannot bound it."""
        with pytest.raises(Refusal) as caught:
            adapter_estimate(architecture_config=None, base_param_count=1_200_000_000)
        assert caught.value.code == "budget_spec_incomplete"

    def test_a_parameter_count_WITH_an_adapter_count_works(self) -> None:
        estimate = adapter_estimate(
            architecture_config=None,
            base_param_count=1_200_000_000,
            adapter_param_count=4_000_000,
        )
        assert estimate.basis == "weights"
        assert estimate.base_param_count == 1_200_000_000

    def test_the_basis_says_whether_the_base_count_was_derived_or_measured(self) -> None:
        assert adapter_estimate().basis == "config"


class TestTheRecordNamesEveryTermAndItsScale:
    def test_the_breakdown_names_each_term_separately(self) -> None:
        """FR-008.9: *an operator who is over by 3 GB needs to know which term to change.*"""
        record = adapter_estimate().as_record()
        for key in (
            "weights_gib",
            "gradients_gib",
            "fp32_master_gib",
            "optimizer_states_gib",
            "activations_gib_low",
            "activations_gib_high",
            "total_gib_low",
            "total_gib_high",
        ):
            assert key in record, key

    def test_every_number_names_its_scale(self) -> None:
        record = adapter_estimate().as_record()
        for key, value in record.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                # `_gib_low` / `_gib_high` name the scale AND the end of the range, which
                # is the stronger form: an activation figure is a range, not a point.
                assert "_gib" in key or key.endswith("_count"), f"{key} does not name its scale"

    def test_the_record_says_it_is_an_adapter_run_and_how_the_figures_were_derived(self) -> None:
        record = adapter_estimate().as_record()
        assert record["run_type"] == "adapter"
        assert record["basis"] == "config"
        assert record["adapter_param_basis"] == "bound"

    def test_the_pessimistic_end_is_what_a_guard_would_compare(self) -> None:
        estimate = adapter_estimate()
        assert estimate.total_high_bytes > estimate.total_low_bytes
        assert estimate.total_high_bytes == estimate.fixed_bytes + estimate.activation_high_bytes


class TestTheModuleIsPureArithmetic:
    def test_it_imports_no_torch_and_makes_no_cuda_call(self) -> None:
        """What makes 4.0 shippable alone (FR-008.17) and runnable with no card (ADR-023).
        Asserted on the module's imports, not by convention."""
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[3] / "backend/src/training/runtypes/adapter_budget.py"
        ).read_text(encoding="utf-8")
        imported: set[str] = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        for forbidden in ("torch", "peft", "transformers", "safetensors"):
            assert forbidden not in imported, forbidden

    def test_the_whole_module_runs_with_no_gpu_present(self) -> None:
        """Not a tautology on this host: ``torch`` is not installed here, so an accidental
        import would make every test in this file an error rather than a failure."""
        assert adapter_estimate().total_high_bytes > 0

    def test_free_vram_is_NOT_an_input_to_the_estimator(self) -> None:
        """The estimator is pure; the comparison lives in the guard. That keeps the
        arithmetic unit-testable with no card and the refusal in one place."""
        import inspect

        parameters = inspect.signature(adapter_budget.estimate).parameters
        assert not any("free" in name or "vram" in name for name in parameters)


#: meta-llama/Llama-3.1-8B-Instruct's config.json dimensions (the 2026-12-20 live case).
LLAMA_8B_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 128256,
    "tie_word_embeddings": False,
}

LORA_QV: dict[str, Any] = {"rank": 8, "alpha": 16.0, "target_modules": ["q_proj", "v_proj"]}


def _refusal_estimate(guard: Any, config: dict[str, Any]) -> dict[str, Any]:
    from training.acquisition.base import AcquisitionMode, AcquisitionSpec

    with pytest.raises(Refusal) as caught:
        guard.check(AcquisitionSpec(mode=AcquisitionMode.CREATE, config=config), cfg())
    assert caught.value.code == "budget_exceeded"
    estimate: dict[str, Any] = caught.value.details["estimate"]
    return estimate


class TestTheGuardPricesAnAdapterRun:
    """The binding, asserted through the guard ``preflight`` actually builds."""

    @staticmethod
    def _device(free_bytes: int) -> Any:
        from core.gpu import Device

        return Device(uuid="GPU-" + "0" * 32, index=0, name="card", free_memory_bytes=free_bytes)

    def test_an_8B_adapter_run_is_priced_far_below_its_full_fine_tune(self) -> None:
        from services import acquisition as acquisition_service

        device = self._device(GIB)  # small, so both refuse and quote their estimate
        full = _refusal_estimate(acquisition_service.guard_for(device), LLAMA_8B_CONFIG)
        adapter = _refusal_estimate(
            acquisition_service.guard_for(device, adapter=LORA_QV), LLAMA_8B_CONFIG
        )
        assert adapter["run_type"] == "adapter"
        assert "run_type" not in full or full["run_type"] != "adapter"
        # Full fine-tune: ~75-93 GiB. Adapter: base weights + activations, under half of it.
        assert full["total_gib_high"] > 80
        assert adapter["total_gib_high"] < full["total_gib_high"] / 2
        # The adapter-sized terms are megabytes, not the base's gigabytes.
        assert adapter["gradients_gib"] < 0.1
        assert adapter["optimizer_states_gib"] < 0.1

    def test_the_validator_passes_the_adapter_configuration_to_preflight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The second line of the binding: ``_live_budget`` -> ``preflight(adapter=...)``.
        Payload and call count, not "was called"."""
        from types import SimpleNamespace

        from services import acquisition as acquisition_service
        from services import hub_access, run_definition
        from training import run_config, runtypes

        calls: list[dict[str, Any]] = []

        class StopError(Exception):
            pass

        def fake_preflight(spec: Any, cfg_: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            raise StopError

        monkeypatch.setattr(acquisition_service, "preflight", fake_preflight)
        monkeypatch.setattr(acquisition_service, "resolve_submit_device", lambda _r: None)
        monkeypatch.setattr(run_config, "source_batch_size", lambda *_a: None)
        monkeypatch.setattr(
            runtypes, "resolve", lambda _n: SimpleNamespace(preflight=lambda *a, **k: None)
        )
        monkeypatch.setattr(run_definition, "_budget_inputs", lambda *_a: (object(), cfg()))
        monkeypatch.setattr(hub_access, "hub_token", lambda: False)

        for run_type, expected in (("adapter", LORA_QV), ("change", None)):
            definition = SimpleNamespace(
                run_type=run_type,
                adapter=LORA_QV,
                run_configuration={},
                signal_source={"source": "sft"},
                gpu_request="auto",
            )
            with pytest.raises(StopError):
                run_definition._live_budget(definition)  # type: ignore[arg-type]
            assert calls[-1]["adapter"] == expected
        assert len(calls) == 2

    def test_preflight_forwards_the_adapter_configuration_to_guard_for(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The middle line: ``preflight(adapter=...)`` -> ``guard_for(adapter=...)``."""
        from types import SimpleNamespace

        from services import acquisition as acquisition_service

        calls: list[dict[str, Any]] = []

        class StopError(Exception):
            pass

        def fake_guard_for(_device: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            raise StopError

        acquirer = SimpleNamespace(preflight=lambda spec, **_k: spec)
        monkeypatch.setattr(acquisition_service, "guard_for", fake_guard_for)
        monkeypatch.setattr(acquisition_service, "preflight_artifact_roots", lambda: None)
        monkeypatch.setattr(acquisition_service.acquisition, "availability", lambda _m: None)
        monkeypatch.setattr(acquisition_service.acquisition, "resolve", lambda _s: acquirer)

        spec = SimpleNamespace(mode=None)
        with pytest.raises(StopError):
            acquisition_service.preflight(
                spec,  # type: ignore[arg-type]
                cfg(),
                device=self._device(GIB),
                token=False,
                fetch="metadata",
                adapter=LORA_QV,
            )
        assert len(calls) == 1
        assert calls[0]["adapter"] == LORA_QV


# ----------------------------------------------------------------- debt 2026-12-26 item 2
#: An LFM2 hybrid (``layer_types`` as LFM2.5-1.2B's: 10 short-conv blocks, 6 attention blocks),
#: shrunk so the meta-device build is instant. Both block kinds have an ``out_proj``.
LFM2_HYBRID: dict[str, Any] = {
    "model_type": "lfm2",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "layer_types": [
        "conv", "conv", "full_attention", "conv", "conv", "full_attention", "conv", "conv",
        "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
        "full_attention", "conv",
    ],
}  # fmt: skip
ATTENTION_TARGETS = ("q_proj", "k_proj", "v_proj", "self_attn.out_proj")


class TestTheBoundCountsMatchedModules:
    def test_the_count_is_what_build_matches_not_targets_times_layers(self) -> None:
        from training.runtypes.adapters.build import count_matched_modules

        assert count_matched_modules(LFM2_HYBRID, ATTENTION_TARGETS) == 24  # 4 x 6, not 4 x 16
        assert count_matched_modules(LFM2_HYBRID, ("in_proj", "conv.out_proj")) == 20

    def test_a_bare_out_proj_spanning_both_kinds_is_refused_before_pricing(self) -> None:
        """peft's suffix rule matched 34 modules (24 + 10 conv out_proj) where 24 were meant."""
        from training.runtypes.adapters.build import count_matched_modules

        with pytest.raises(Refusal) as caught:
            count_matched_modules(LFM2_HYBRID, ("q_proj", "k_proj", "v_proj", "out_proj"))
        assert caught.value.code == "adapter_target_ambiguous"

    def test_an_unbuildable_architecture_keeps_the_layer_bound(self) -> None:
        from training.runtypes.adapters.build import count_matched_modules

        unknown = {"model_type": "no-such-arch", "hidden_size": 8}
        assert count_matched_modules(unknown, ("q",)) is None

    def test_the_guard_estimator_prices_the_matched_modules(self) -> None:
        """The wiring: the submit guard's estimator passes the matched count, so its figure is
        rank x (hidden + widest) x 24, not x 64."""
        from services.acquisition import adapter_estimator
        from training.acquisition.base import AcquisitionMode, AcquisitionSpec

        spec = AcquisitionSpec(mode=AcquisitionMode.CREATE, config=dict(LFM2_HYBRID))
        lora = {"rank": 8, "alpha": 16.0, "target_modules": list(ATTENTION_TARGETS)}
        got = adapter_estimator(lora)(spec, cfg())
        assert got.adapter_param_count == 8 * (64 + 128) * 24
