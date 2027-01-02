"""FR-028.22: the LoRA init is passed explicitly, recorded, and true of the built tensors.

The manifest's ``adapter.init`` is a claim about the tensors peft drew. These tests check the
claim against the tensors themselves (B all zeros, A Kaiming-uniform within its bound), check
the manifest validates against the vendored schema, and pin ``bias="none"`` (M21).
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from tests.support.conformance import ml_runtime_available
from tests.support.test_adapter_doubles import TINY_CONFIG, adapter_config, optimizer_block
from training.runtypes.adapters import manifest as adapter_manifest
from training.runtypes.adapters import schema as adapter_schema

_available, _why = ml_runtime_available()


def _peft_version() -> str | None:
    try:
        import peft
    except ImportError:
        return None
    return str(peft.__version__)


pytestmark = pytest.mark.skipif(
    not _available or _peft_version() is None, reason=_why or "peft is not installed"
)


def _built(*, attention_bias: bool = False) -> tuple[Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from training.runtypes.adapters.build import build

    config = AutoConfig.for_model(
        TINY_CONFIG["model_type"],
        attention_bias=attention_bias,
        **{k: v for k, v in TINY_CONFIG.items() if k != "model_type"},
    )
    torch.manual_seed(11)
    base = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    return build(base, adapter_config(rank=4, alpha=8.0, target_modules=("q_proj", "v_proj")))


def _manifest(validated: Any) -> dict[str, Any]:
    doc = adapter_manifest.build(
        run_id="run-init",
        step=3,
        base={"name": "LiquidAI/LFM2.5-1.2B-Instruct", "manifest_sha256": None},
        adapter=validated,
        optimizer=optimizer_block(),
    )
    doc["weights_sha256"] = "b" * 64
    return doc


class TestTheInitIsRecorded:
    def test_the_manifest_carries_init_and_validates_against_the_schema(self) -> None:
        _, validated = _built()
        doc = _manifest(validated)
        adapter_schema.validate(doc)
        assert doc["adapter"]["init"] == {
            "lora_A": "kaiming_uniform",
            "lora_B": "zeros",
            "library": f"peft {_peft_version()}",
        }

    def test_init_is_passed_explicitly_and_bias_is_pinned(self) -> None:
        wrapped, _ = _built()
        config = wrapped.peft_config["default"]
        assert config.init_lora_weights is True
        assert config.bias == "none"


class TestTheRecordIsTrueOfTheTensors:
    def test_B_is_zeros_and_A_is_kaiming_uniform(self) -> None:
        wrapped, _ = _built()
        a_seen = b_seen = 0
        for name, parameter in wrapped.named_parameters():
            tensor = parameter.detach()
            if "lora_B" in name:
                b_seen += 1
                assert bool((tensor == 0).all()), f"{name} is not zeros"
            elif "lora_A" in name:
                a_seen += 1
                fan_in = tensor.shape[1]
                # kaiming_uniform_(a=sqrt(5)) draws U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
                bound = 1.0 / math.sqrt(fan_in)
                assert float(tensor.abs().max()) <= bound + 1e-7, f"{name} exceeds its bound"
                assert float(tensor.abs().max()) > 0.5 * bound, f"{name} is not spread out"
                # A uniform on [-b, b] has standard deviation b / sqrt(3).
                std = float(tensor.float().std())
                assert abs(std - bound / math.sqrt(3)) < 0.25 * bound / math.sqrt(3)
        assert a_seen == b_seen == 4


class TestBiasNoneIsPinned:
    """M21: ``bias="all"`` makes the base's biases trainable, and the build refuses it."""

    def test_no_bias_is_trainable_on_a_model_that_has_biases(self) -> None:
        wrapped, _ = _built(attention_bias=True)
        assert any("bias" in name for name, _ in wrapped.named_parameters())
        trainable_biases = [
            name for name, p in wrapped.named_parameters() if p.requires_grad and "bias" in name
        ]
        assert trainable_biases == []


def test_the_adapter_list_row_carries_the_stored_init() -> None:
    """Review 028-2 (M20 survived): the adapter row an API answer carries reads ``init`` from the
    stored adapter block, and reads null for an adapter trained before 028."""
    from datetime import UTC, datetime

    from models.adapter import Adapter
    from services.reindex import _adapter_payload

    init = {"lora_A": "kaiming_uniform", "lora_B": "zeros", "library": "peft 0.21.2"}

    def row(config: dict | None) -> Adapter:
        return Adapter(
            name="a",
            run_id="r",
            step=1,
            domain=None,
            domain_state="absent",
            base_name="b",
            weights_sha256="0" * 64,
            manifest_sha256="0" * 64,
            adapter_config=config,
            path="/x",
            created_at=datetime(2026, 12, 18, tzinfo=UTC),
        )

    assert _adapter_payload(row({"rank": 8, "init": init}))["init"] == init
    assert _adapter_payload(row({"rank": 8}))["init"] is None
    assert _adapter_payload(row(None))["init"] is None
