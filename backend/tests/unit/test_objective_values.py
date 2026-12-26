"""SFT's loss value and GRPO's gradient and sign, with real tiny models  (FR-028.10; N-08).

No patched ``cross_entropy``: the SFT value is compared with an independent per-token loop
(M12 shift removed, M13 ``reduction="sum"``), and GRPO's gradient with a hand-written Dr. GRPO
surrogate at ratio 1, whose sign must raise the higher-reward completion's log-probability after
one SGD step (M10).
"""

from __future__ import annotations

import math

import torch

from tests.support.enh018 import Tok, ids_of, seq_lp, tiny
from training.objectives import grpo, sft
from training.signals.base import BatchCounts, SupervisedExample, TrainingBatch
from training.signals.reward import group

ROWS = (
    SupervisedExample("a", "ab", "cdef"),
    SupervisedExample("b", "xyz", "q"),
)


def _independent_sft(model: torch.nn.Module) -> float:
    """Token-weighted mean of -log p over every labelled completion token, by a plain loop."""
    total, count = 0.0, 0
    for row in ROWS:
        ids = ids_of(row.prompt + row.completion)
        logits = model(input_ids=torch.tensor([ids])).logits[0].double()
        for t in range(len(row.prompt), len(ids)):
            total -= float(torch.log_softmax(logits[t - 1], -1)[ids[t]])
            count += 1
    return total / count


def test_sft_is_the_token_weighted_mean_over_completion_tokens() -> None:
    model = tiny(0)
    batch = TrainingBatch(
        objective="sft",
        record={},
        examples=ROWS,
        counts=BatchCounts(admitted=2),
        masking_policy="completion_only",
        tokenizer=Tok(),
    )
    got = float(sft.OBJECTIVE.loss(model, batch))
    assert math.isclose(got, _independent_sft(model), rel_tol=1e-5)


def _grpo_batch(g: object) -> TrainingBatch:
    return TrainingBatch(
        objective="grpo",
        record={},
        examples=(g,),
        counts=BatchCounts(admitted=1),
        tokenizer=Tok(),
        kl_coefficient=0.0,
    )


def test_grpo_gradient_is_dr_grpo_at_ratio_one() -> None:
    g = group("p", "ab", ["cd", "a much longer one", "xyz"], [0.2, 0.9, 0.4])
    code_model, hand_model = tiny(0), tiny(0)
    grpo.OBJECTIVE.loss(code_model, _grpo_batch(g)).backward()
    mean = sum(g.scores) / len(g.scores)
    hand = sum(
        -(score - mean) * seq_lp(hand_model, g.prompt, completion)
        for score, completion in zip(g.scores, g.completions, strict=True)
    ) / len(g.completions)
    hand.backward()
    code = torch.cat([p.grad.flatten() for p in code_model.parameters() if p.grad is not None])
    want = torch.cat([p.grad.flatten() for p in hand_model.parameters() if p.grad is not None])
    assert float((code.double() - want.double()).norm() / want.double().norm()) < 1e-5


def test_one_sgd_step_raises_the_higher_reward_completion() -> None:
    g = group("p", "ab", ["cd", "xy"], [0.0, 1.0])
    model = tiny(0)
    before = float(seq_lp(model, "ab", "xy"))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    grpo.OBJECTIVE.loss(model, _grpo_batch(g)).backward()
    optimizer.step()
    assert float(seq_lp(model, "ab", "xy")) > before
