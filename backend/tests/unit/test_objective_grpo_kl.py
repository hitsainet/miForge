"""GRPO's optional KL term  (FR-028.8; F-06; FTID §5; FTASKS 2.3's KL-0 record).

``k3 = exp(rho) - rho - 1`` per completion token, ``rho = log pi_ref - log pi_theta``
(arXiv 2402.03300 Eq. 4), added as ``beta_KL * k3`` inside the token sum. At ``beta_KL = 0``
the reference forward is skipped and the loss is bit-identical to the value recorded on
2026-12-16 before grpo.py changed.
"""

from __future__ import annotations

import pytest
import torch

from core.errors import Refusal
from tests.support.enh018 import Tok, seq_lp, tiny
from training.objectives import grpo
from training.objectives.reference import FrozenCopyReference
from training.signals.base import BatchCounts, SourceSpec, TrainingBatch
from training.signals.reward import group
from training.signals.settings import require_grpo_terms

#: FTASKS 2.3: ``grpo.OBJECTIVE.loss(tiny(0), group("p","ab",["cd","a much longer one","xyz"],
#: [0.2,0.9,0.4]))`` with ``Tok`` at ba2843e2, before this feature touched grpo.py. float32 bytes.
KL0_LOSS_HEX = "83f01741"
KL0_LOSS = 9.49621868133545


def _batch(g: object, kl: float, reference: object = None) -> TrainingBatch:
    return TrainingBatch(
        objective="grpo",
        record={},
        examples=(g,),
        counts=BatchCounts(admitted=1),
        tokenizer=Tok(),
        kl_coefficient=kl,
        reference=reference,
    )


def test_kl_zero_is_todays_loss_bit_for_bit() -> None:
    g = group("p", "ab", ["cd", "a much longer one", "xyz"], [0.2, 0.9, 0.4])
    loss = grpo.OBJECTIVE.loss(tiny(0), _batch(g, 0.0))
    assert loss.detach().numpy().tobytes().hex() == KL0_LOSS_HEX
    assert loss.item() == KL0_LOSS


def test_kl_zero_never_calls_the_reference() -> None:
    class Never:
        realised = "frozen_copy"

        def logprob(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("the reference forward must be skipped at KL 0")

    g = group("p", "ab", ["cd", "xyz"], [0.2, 0.9])
    grpo.OBJECTIVE.loss(tiny(0), _batch(g, 0.0, Never()))


def test_k3_is_non_negative_and_zero_at_equality() -> None:
    torch.manual_seed(0)
    a, b = torch.randn(50), torch.randn(50)
    assert bool((grpo.k3(a, b) >= 0).all())
    assert float(grpo.k3(a, a).abs().max()) == 0.0


def test_equal_rewards_with_kl_pull_the_policy_back_to_the_reference() -> None:
    """Equal rewards give zero advantage, so without KL the gradient is zero (findings F-06).
    With KL 0.1 the gradient is non-zero and one SGD step moves log pi toward log pi_ref."""
    g = group("p", "ab", ["cd", "xyz"], [0.5, 0.5])
    policy, reference = tiny(0), tiny(1)
    gap_before = sum(
        float((seq_lp(policy, "ab", c) - seq_lp(reference, "ab", c)).abs()) for c in g.completions
    )
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.05)
    grpo.OBJECTIVE.loss(policy, _batch(g, 0.1, FrozenCopyReference(reference))).backward()
    norm = sum(float(p.grad.norm()) for p in policy.parameters() if p.grad is not None)
    assert norm > 0
    optimizer.step()
    gap_after = sum(
        float((seq_lp(policy, "ab", c) - seq_lp(reference, "ab", c)).abs()) for c in g.completions
    )
    assert gap_after < gap_before


def test_kl_is_zero_when_policy_is_the_reference() -> None:
    g = group("p", "ab", ["cd", "xyz"], [0.5, 0.5])
    policy = tiny(0)
    loss = grpo.OBJECTIVE.loss(policy, _batch(g, 0.1, FrozenCopyReference(tiny(0))))
    assert float(loss) == pytest.approx(0.0, abs=1e-7)


def test_kl_above_zero_with_no_bound_reference_refuses() -> None:
    g = group("p", "ab", ["cd", "xyz"], [0.2, 0.9])
    with pytest.raises(Refusal) as caught:
        grpo.OBJECTIVE.loss(tiny(0), _batch(g, 0.1, None))
    assert caught.value.code == "kl_reference_required"


class TestTheTerms:
    def test_kl_above_zero_needs_a_frozen_copy_reference(self) -> None:
        with pytest.raises(Refusal) as caught:
            require_grpo_terms(SourceSpec(source="reward", grpo={"kl_coefficient": 0.1}))
        assert caught.value.code == "kl_reference_required"

    def test_kl_zero_needs_no_reference(self) -> None:
        terms = require_grpo_terms(SourceSpec(source="reward", grpo={"kl_coefficient": 0.0}))
        assert terms is not None and terms.kl_coefficient == 0.0

    def test_no_block_states_the_term_off(self) -> None:
        assert require_grpo_terms(SourceSpec(source="reward")) is None
