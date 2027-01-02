"""DPO's loss value is Eq. 7 with sequence sums  (FR-028.4; F-02, F-04; M2-M7).

Known values against an INDEPENDENT log-probability loop (``tests.support.enh018.seq_lp``),
beta 0.1 and 0.5, two pairs of unequal length, reference from a second model. Each of M2-M7
(reference sign, chosen/rejected swap, leading minus, mean->sum, mask, label shift) moves the
code's value off the independent one.
"""

from __future__ import annotations

import math

import pytest

from tests.support.enh018 import Tok, dpo_eq7, seq_lp, tiny
from training.objectives import dpo
from training.objectives.reference import FrozenCopyReference
from training.signals.base import BatchCounts, PreferenceExample, TrainingBatch

PAIRS = (
    PreferenceExample("p1", "ab", "good", "bad"),
    PreferenceExample("p2", "xyz", "yes!", "a longer no"),
)


@pytest.mark.parametrize("beta", [0.1, 0.5])
def test_the_loss_is_eq7_against_an_independent_loop(beta: float) -> None:
    policy, reference = tiny(0), tiny(1)
    batch = TrainingBatch(
        objective="dpo",
        record={},
        examples=PAIRS,
        counts=BatchCounts(admitted=2),
        reference_source="frozen_copy",
        tokenizer=Tok(),
        beta=beta,
        reference=FrozenCopyReference(reference),
    )
    pol = [
        (float(seq_lp(policy, e.prompt, e.chosen)), float(seq_lp(policy, e.prompt, e.rejected)))
        for e in PAIRS
    ]
    ref = [
        (
            float(seq_lp(reference, e.prompt, e.chosen)),
            float(seq_lp(reference, e.prompt, e.rejected)),
        )
        for e in PAIRS
    ]
    expected = dpo_eq7(pol, ref, beta)
    assert math.isclose(float(dpo.OBJECTIVE.loss(policy, batch)), expected, abs_tol=5e-6)


def test_sequence_logprob_equals_the_independent_sum() -> None:
    model = tiny(0)
    for e in PAIRS:
        got = float(dpo.sequence_logprob(model, Tok(), e.prompt, e.chosen))
        assert math.isclose(got, float(seq_lp(model, e.prompt, e.chosen)), abs_tol=1e-5)
