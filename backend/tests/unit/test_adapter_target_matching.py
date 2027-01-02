"""Adapter targets resolve to explicit modules, and a suffix meaning two kinds of block is refused.

``peft`` matches a target as a suffix of a module path, so ``out_proj`` adapted the output
projection of every block that used the name - attention and convolution alike - and nothing
reported it (2026-12-22: 34 modules adapted where 24 were meant). The kind of block is read
from the module tree (the parent's class), never from a model name or a layer count.
"""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from training.runtypes.adapters.build import build, match_target_modules

torch = pytest.importorskip("torch")
pytest.importorskip("peft")


class Attn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8)
        self.out_proj = torch.nn.Linear(8, 8)


class ShortConv(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj = torch.nn.Linear(8, 8)
        self.out_proj = torch.nn.Linear(8, 8)


class Hybrid(torch.nn.Module):
    """Two attention layers and three convolution layers, both with an ``out_proj``."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for kind in (Attn, ShortConv, Attn, ShortConv, ShortConv):
            layer = torch.nn.Module()
            if kind is Attn:
                layer.self_attn = Attn()
            else:
                layer.conv = ShortConv()
            self.layers.append(layer)

    def forward(self, x: Any) -> Any:  # pragma: no cover - never stepped here
        return x

    def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> Any:
        """peft's causal-LM wrapper reads it at construction; never called here."""
        return kwargs  # pragma: no cover


def _config(*targets: str) -> dict[str, Any]:
    return {"rank": 2, "alpha": 4.0, "dropout": 0.0, "target_modules": list(targets)}


def _adapted(wrapped: Any) -> list[str]:
    return sorted(
        name.removesuffix(".lora_A.default.weight")
        for name, _ in wrapped.named_parameters()
        if name.endswith(".lora_A.default.weight")
    )


class TestASuffixMeaningTwoKindsOfBlockIsRefused:
    def test_out_proj_under_attention_and_conv_is_refused_with_the_qualified_choices(
        self,
    ) -> None:
        with pytest.raises(Refusal) as caught:
            match_target_modules(Hybrid(), ["out_proj"])
        assert caught.value.code == "adapter_target_ambiguous"
        assert caught.value.details["matched"] == {"Attn": 2, "ShortConv": 3}
        assert caught.value.details["qualified"] == {
            "Attn": ["self_attn.out_proj"],
            "ShortConv": ["conv.out_proj"],
        }

    def test_build_refuses_before_peft_adapts_anything(self) -> None:
        with pytest.raises(Refusal) as caught:
            build(Hybrid(), _config("out_proj"))
        assert caught.value.code == "adapter_target_ambiguous"

    def test_a_target_matching_nothing_is_refused(self) -> None:
        with pytest.raises(Refusal) as caught:
            match_target_modules(Hybrid(), ["o_proj"])
        assert caught.value.code == "adapter_target_unmatched"


class TestTheQualifiedTargetAdaptsOnlyItsBlock:
    def test_the_match_names_exactly_the_attention_projections(self) -> None:
        matched = match_target_modules(Hybrid(), ["self_attn.out_proj", "q_proj"])
        assert matched.names == (
            "layers.0.self_attn.q_proj",
            "layers.0.self_attn.out_proj",
            "layers.2.self_attn.q_proj",
            "layers.2.self_attn.out_proj",
        )
        assert matched.report() == {
            "matched_count": 4,
            "by_target": {"self_attn.out_proj": 2, "q_proj": 2},
        }

    def test_peft_adapts_exactly_the_matched_modules(self) -> None:
        wrapped, _ = build(Hybrid(), _config("self_attn.out_proj"))
        assert _adapted(wrapped) == [
            "base_model.model.layers.0.self_attn.out_proj",
            "base_model.model.layers.2.self_attn.out_proj",
        ]

    def test_peft_is_handed_the_explicit_paths_not_the_suffix(self) -> None:
        """What peft records in ``adapter_config.json`` is what was matched, so the saved
        adapter names its modules rather than a suffix a reader must re-resolve."""
        wrapped, _ = build(Hybrid(), _config("self_attn.out_proj"))
        assert set(wrapped.peft_config["default"].target_modules) == {
            "layers.0.self_attn.out_proj",
            "layers.2.self_attn.out_proj",
        }
