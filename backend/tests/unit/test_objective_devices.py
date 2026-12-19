"""DPO and GRPO build their inputs on the model's device  (FR-028.3; N-04).

``sequence_logprob`` built ``torch.tensor([input_ids])`` with no device, so with the model on a
card SFT ran and DPO and GRPO raised a device mismatch. The parameters here sit on the ``meta``
device, which stands in for "not the CPU" without a card: a forward spy asserts the inputs
arrive on the parameters' device. A ``gpu``-marked twin runs one real step on the card.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tests.support.enh018 import VOCAB, Tok, tiny
from training.objectives import dpo, grpo
from training.objectives.base import device_of
from training.signals.base import BatchCounts, PreferenceExample, TrainingBatch
from training.signals.reward import group


class _Spy(torch.nn.Module):
    def __init__(self, inner: Any) -> None:
        super().__init__()
        self.inner = inner
        self.devices: list[tuple[torch.device, torch.device]] = []

    def forward(self, input_ids: Any, attention_mask: Any = None) -> Any:
        own = next(self.inner.parameters()).device
        self.devices.append((input_ids.device, own))
        assert input_ids.device == own, f"inputs on {input_ids.device}, model on {own}"
        if attention_mask is not None:
            assert attention_mask.device == own
        # Llama's own forward cannot run on `meta` (its mask builder reads a value), so the
        # spy answers with logits of the right shape on the parameters' device.
        from types import SimpleNamespace

        logits = torch.zeros(*input_ids.shape, VOCAB, device=own)
        return SimpleNamespace(logits=logits)


class _ZeroReference:
    realised = "precomputed"
    source = "precomputed"

    def for_pair(self, example: Any, tokenizer: Any) -> tuple[float, float]:
        return 0.0, 0.0


def _meta_spy() -> _Spy:
    return _Spy(tiny(0).to("meta"))


def test_device_of_reads_the_parameters() -> None:
    assert device_of(tiny(0).to("meta")) == torch.device("meta")
    assert device_of(object()) is None


def test_reproduces_N04() -> None:
    spy = _meta_spy()
    dpo_batch = TrainingBatch(
        objective="dpo",
        record={},
        examples=(PreferenceExample("p1", "ab", "good", "bad"),),
        counts=BatchCounts(admitted=1),
        reference_source="precomputed",
        tokenizer=Tok(),
        beta=0.1,
        reference=_ZeroReference(),
    )
    dpo.OBJECTIVE.loss(spy, dpo_batch)
    grpo_batch = TrainingBatch(
        objective="grpo",
        record={},
        examples=(group("p", "ab", ["cd", "xyz"], [0.2, 0.9]),),
        counts=BatchCounts(admitted=1),
        tokenizer=Tok(),
        kl_coefficient=0.0,
    )
    grpo.OBJECTIVE.loss(spy, grpo_batch)
    assert len(spy.devices) == 4
    assert all(d == (torch.device("meta"), torch.device("meta")) for d in spy.devices)


@pytest.mark.gpu
def test_one_real_dpo_step_on_the_card() -> None:  # pragma: no cover - needs a card
    if not torch.cuda.is_available():
        pytest.skip("no card")
    model = tiny(0).to("cuda")
    batch = TrainingBatch(
        objective="dpo",
        record={},
        examples=(PreferenceExample("p1", "ab", "good", "bad"),),
        counts=BatchCounts(admitted=1),
        reference_source="precomputed",
        tokenizer=Tok(),
        beta=0.1,
        reference=_ZeroReference(),
    )
    dpo.OBJECTIVE.loss(model, batch).backward()
