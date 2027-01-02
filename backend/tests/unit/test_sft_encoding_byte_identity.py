"""Today's SFT ids and labels, recorded before ENH-018 changed chat rows  (FTASKS 2.3; FR-028.16).

E16 changes what a ``messages`` row trains on under ``completion_only``. Everything else must
not move: a plain row, a prompt/completion row (both policies) and a ``messages`` row under
``whole_sequence`` give exactly the ids and labels recorded here on 2026-12-16, at ``ba2843e2``,
before the change. The values are literals, not recomputed, so a change to the encoder shows.

The ids and labels are read **through** ``sft.OBJECTIVE.loss`` (``pad`` is spied, the forward
pass is stopped), so the dispatch the loss takes is what is pinned, not a helper beside it.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.support.enh018 import Tok
from training.objectives import sft
from training.signals.base import BatchCounts, SupervisedExample, TrainingBatch

PLAIN_IDS = [104, 105, 32, 116, 104, 101, 114, 101]
PC_IDS = [81, 58, 32, 50, 43, 50, 63, 65, 58, 32, 52]
PC_COMPLETION_ONLY = [-100, -100, -100, -100, -100, -100, -100, 65, 58, 32, 52]
CHAT_IDS = [60, 124, 117, 115, 101, 114, 124, 62, 104, 105, 10, 60, 124, 97, 115, 115, 105]
CHAT_IDS += [115, 116, 97, 110, 116, 124, 62, 121, 111, 10]
CHAT = (
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "yo"},
)


class _StopError(Exception):
    pass


def through_loss(
    monkeypatch: pytest.MonkeyPatch, example: SupervisedExample, policy: str
) -> tuple[list[int], list[int]]:
    padded: list[list[list[int]]] = []
    real_pad = sft.pad

    def spy(sequences: Any, *, value: int) -> Any:
        padded.append([list(s) for s in sequences])
        return real_pad(sequences, value=value)

    def stop(*_: Any) -> Any:
        raise _StopError

    monkeypatch.setattr(sft, "pad", spy)
    monkeypatch.setattr(sft, "_logits", stop)
    batch = TrainingBatch(
        objective="sft",
        record={},
        examples=(example,),
        counts=BatchCounts(
            generated=0, admitted=1, dropped=0, ties=0, exhausted=False, requested=1
        ),
        tokenizer=Tok(),
        masking_policy=policy,
    )
    with pytest.raises(_StopError):
        sft.OBJECTIVE.loss(object(), batch)
    assert len(padded) == 2, "the loss pads ids once and labels once"
    return padded[0][0], padded[1][0]


@pytest.mark.parametrize("policy", ["completion_only", "whole_sequence"])
def test_a_plain_row_is_unchanged(monkeypatch: pytest.MonkeyPatch, policy: str) -> None:
    example = SupervisedExample(prompt_id="p", prompt="", completion="hi there")
    assert through_loss(monkeypatch, example, policy) == (PLAIN_IDS, PLAIN_IDS)


@pytest.mark.parametrize(
    ("policy", "labels"),
    [("completion_only", PC_COMPLETION_ONLY), ("whole_sequence", PC_IDS)],
)
def test_a_prompt_completion_row_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, policy: str, labels: list[int]
) -> None:
    example = SupervisedExample(prompt_id="p", prompt="Q: 2+2?", completion="A: 4")
    assert through_loss(monkeypatch, example, policy) == (PC_IDS, labels)


def test_a_messages_row_under_whole_sequence_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The example exactly as `corpus._example` built it at ba2843e2: rendered text as the
    # completion, an empty prompt, the messages kept beside it.
    example = SupervisedExample(
        prompt_id="p",
        prompt="",
        completion="<|user|>hi\n<|assistant|>yo\n",
        messages=CHAT,
    )
    assert through_loss(monkeypatch, example, "whole_sequence") == (CHAT_IDS, CHAT_IDS)
