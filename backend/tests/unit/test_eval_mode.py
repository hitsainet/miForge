"""FR-028.14 (N-09): scoring and generation forwards run with dropout off.

``torch.inference_mode`` leaves dropout on (T9). A LoRA adapter with dropout 0.1 in train
mode answers one input two ways; under ``scoring_mode`` it answers once, and every
submodule's own prior ``training`` flag is back afterwards (peft wrappers mix modes).
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from providers.base import GenerationParams
from providers.model_handle import AcquiredModelHandle, scoring_mode
from tests.support.enh018 import tiny
from tests.support.generation_fakes import Acquired, TensorTok


def _lora(dropout: float = 0.1) -> Any:
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        tiny(seed=1),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=["q_proj", "v_proj"]),
    )
    # Non-zero B so the dropped path changes the output.
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.5)
    model.train()
    return model


def _dropouts(model: Any) -> list[Any]:
    return [m for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]


def test_reproduces_N09() -> None:
    """Two forwards inside scoring_mode agree exactly; training mode is restored after."""
    model = _lora()
    ids = torch.tensor([[5, 9, 17, 33, 2, 8]])
    with torch.inference_mode():
        a, b = model(input_ids=ids).logits, model(input_ids=ids).logits
    assert not torch.equal(a, b), "the fixture must show dropout noise outside scoring_mode"

    # A mixed-mode wrapper: one submodule deliberately left in eval.
    frozen = _dropouts(model)[0]
    frozen.eval()
    before = {id(m): m.training for m in model.modules()}
    with scoring_mode(model), torch.inference_mode():
        c, d = model(input_ids=ids).logits, model(input_ids=ids).logits
        assert not any(m.training for m in model.modules())
    assert torch.equal(c, d)
    assert {id(m): m.training for m in model.modules()} == before
    assert frozen.training is False and model.training is True


def test_the_handle_generates_with_dropout_off_and_restores() -> None:
    """The production generate path (signals and in-run scoring) is wrapped (wiring)."""
    model = _lora()
    seen: list[bool] = []
    hook = _dropouts(model)[0].register_forward_hook(
        lambda mod, _in, _out: seen.append(mod.training)
    )
    handle = AcquiredModelHandle(Acquired(model, TensorTok()), step=0)
    handle.generate(["ab", "cd"], GenerationParams(max_tokens=3))
    hook.remove()
    assert seen and not any(seen)
    assert all(m.training for m in _dropouts(model))


def test_flags_are_restored_when_the_forward_raises() -> None:
    model = _lora()
    with pytest.raises(RuntimeError), scoring_mode(model):
        raise RuntimeError("boom")
    assert all(m.training for m in _dropouts(model))


def test_the_reference_forward_runs_with_dropout_off() -> None:
    """FR-028.14 for the reference (FTDD §4.1): the frozen copy's and the disabled adapter's
    log-probabilities do not move between two calls on a model left in training mode, and the
    mode is restored after. Added at the 028 merge, when the reference's own mode switch was
    replaced by ``scoring_mode``: dropping it left every reference test green."""
    from tests.support.enh018 import Tok
    from training.objectives.reference import AdapterDisabledReference, FrozenCopyReference

    model = _lora(dropout=0.5)
    model.train()
    for reference in (FrozenCopyReference(model), AdapterDisabledReference(model)):
        first = reference.logprob(Tok(), "abc", "defgh")
        second = reference.logprob(Tok(), "abc", "defgh")
        assert torch.equal(first, second), type(reference).__name__
        assert all(d.training for d in _dropouts(model))
