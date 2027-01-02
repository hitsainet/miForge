"""A group-relative policy gradient, **with no value network**  (R-02.7).

*"A policy-gradient objective (GRPO or equivalent, no value network."* The "no value
network" clause is **requirement text, so it is a testable property** and not a stylistic
note: this module creates no module, no parameter and no optimizer group of its own, and
AC-002.11 asserts it by inspecting the real optimizer's parameter groups before and after a
step rather than by reading this file.

## The advantage is the group's own spread

Each completion's advantage is its reward minus the group's mean. That is the whole reason
a value network is unnecessary - the group supplies the baseline - and it is also why a
**zero-spread group applies numerically nothing**: subtract the mean from a constant and
every advantage is zero, so the step runs in full and the update is zero. The group is
**recorded with its statistics and its named signal** rather than skipped
(:mod:`training.signals.reward`), because skipping it would hide the one failure in this
feature that costs a full GPU step and reports a healthy loss.
"""

from __future__ import annotations

import logging
from typing import Any

from core.errors import refuse
from training.objectives.base import require_examples, torch_module
from training.objectives.dpo import sequence_logprob
from training.signals.base import RewardGroup

NAME = "grpo"

log = logging.getLogger(__name__)


def k3(policy_logprobs: Any, reference_logprobs: Any) -> Any:
    """The per-token KL estimate of arXiv 2402.03300 Eq. 4: ``exp(rho) - rho - 1`` with
    ``rho = log pi_ref - log pi_theta``. Non-negative, and 0 exactly where the two agree."""
    torch = torch_module()
    rho = reference_logprobs - policy_logprobs
    return torch.exp(rho) - rho - 1


def advantages(scores: tuple[float, ...]) -> list[float]:
    """Each member's reward minus the group's mean. **Pure, and tested as such.**

    Not divided by the standard deviation: a zero-spread group would then be a division by
    zero, and the common guard - adding an epsilon - turns a group that learned nothing into
    a group with enormous normalised advantages for whichever member rounded up. The raw
    centred advantage is zero for every member, which is the truth, and the signal beside it
    is what says so.
    """
    mean = sum(scores) / len(scores)
    return [score - mean for score in scores]


class GroupRelativePolicyGradient:
    """``grpo``: a group-relative policy gradient. **No second trainable module.**"""

    name = NAME

    def loss(self, model: Any, batch: Any) -> Any:
        """The scalar policy-gradient loss. ``backward()`` is the step's.

        Dr. GRPO at ratio 1 (arXiv 2503.20783), divided by the batch's completion count N:
        ``L = (1/N) sum_i sum_t (-A_i log pi(o_it) + beta_KL k3_it)`` (FTID §5). At
        ``beta_KL = 0`` the reference is never called and the loss is today's, bit for bit.
        """
        groups = require_examples(batch, RewardGroup, NAME)
        tokenizer = batch.tokenizer
        kl_coefficient = batch.kl_coefficient
        if kl_coefficient is None:
            raise refuse(
                "grpo_kl_coefficient_absent",
                "This GRPO batch states no KL coefficient. It comes from the run definition "
                "(signal_source.grpo.kl_coefficient; 0 states the term is off) through the "
                "batch's assembly; a batch without it skipped that step.",
                objective=NAME,
            )
        reference = batch.reference
        if kl_coefficient > 0 and reference is None:
            raise refuse(
                "kl_reference_required",
                f"This GRPO batch has KL coefficient {kl_coefficient} and no bound reference, "
                f"so there is nothing to measure the divergence from.",
                objective=NAME,
            )
        torch = torch_module()

        terms = []
        kl_values = []
        for group in groups:
            for advantage, completion in zip(
                advantages(group.scores), group.completions, strict=True
            ):
                if kl_coefficient > 0:
                    per_token = sequence_logprob(
                        model, tokenizer, group.prompt, completion, per_token=True
                    )
                    reference_tokens = reference.logprob(
                        tokenizer, group.prompt, completion, per_token=True
                    ).detach()
                    kl = k3(per_token, reference_tokens)
                    kl_values.append(kl.detach())
                    terms.append(
                        -float(advantage) * per_token.sum() + float(kl_coefficient) * kl.sum()
                    )
                    continue
                logprob = sequence_logprob(model, tokenizer, group.prompt, completion)
                # The advantage is a constant with respect to the parameters - it comes
                # from the grader, not from the model - so it is a plain float and carries
                # no gradient. Making it a tensor with `requires_grad` would backpropagate
                # into the reward, which is not what a policy gradient is.
                terms.append(-float(advantage) * logprob)
        if kl_values:
            log.info(
                "objective terms",
                extra={
                    "code": "objective_terms",
                    "objective": NAME,
                    "kl_coefficient": float(kl_coefficient),
                    "kl_mean": float(torch.cat(kl_values).mean()),
                },
            )
        return torch.stack(terms).mean()


OBJECTIVE = GroupRelativePolicyGradient()
