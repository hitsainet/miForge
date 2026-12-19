"""Shared setup for feature 028's reproductions (ENH-018; FTASKS 2.1).

Ported from the findings report's ``common.py`` (miStudio ``specs/ENH-018-math-corrections/
research/miForge-findings.md``, "Shared setup"). Three pieces:

- :func:`tiny`: a two-layer Llama from config, built on CPU, seeded, in ``eval()`` unless asked;
- :class:`Tok`: one token per character, ``ord(c) % VOCAB``, no special tokens. It also renders a
  toy chat template so the assistant-span labelling (E16) can be checked without a real tokenizer;
- :func:`seq_lp`: an INDEPENDENT log-probability of a completion given a prompt, a plain loop over
  the completion's positions in float64. It shares no code with ``training.objectives`` on
  purpose: a known-value test that reuses the code under test agrees with itself by construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

VOCAB = 128
CFG: dict[str, Any] = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": VOCAB,
    "tie_word_embeddings": True,
}


def tiny(seed: int = 0, dtype: torch.dtype | None = None, *, train: bool = False) -> Any:
    """A tiny causal LM with deterministic weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]
        AutoConfig.for_model("llama", **CFG)
    )
    model.train(train)
    return model if dtype is None else model.to(dtype)


def ids_of(text: str) -> list[int]:
    return [ord(c) % VOCAB for c in text]


class Tok:
    """One token per character. ``chat_template`` renders ``<|role|>content\\n`` per message."""

    pad_token_id = 0
    eos_token_id = 0
    chat_template = "toy"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return ids_of(text)

    def __call__(self, text: str, add_special_tokens: bool = False, **_: Any) -> dict[str, Any]:
        return {"input_ids": ids_of(text)}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids)

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **_: Any,
    ) -> Any:
        text = "".join(f"<|{m['role']}|>{m['content']}\n" for m in messages)
        if add_generation_prompt:
            text += "<|assistant|>"
        return ids_of(text) if tokenize else text


class RewritingTok(Tok):
    """A template that is NOT prefix-stable: it renders earlier turns differently once a later
    turn exists (the last message is upper-cased only when it is the last). E16's refusal case."""

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kw: Any,
    ) -> Any:
        msgs = [dict(m) for m in messages]
        if msgs:
            msgs[-1]["content"] = msgs[-1]["content"].upper()
        return super().apply_chat_template(
            msgs, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )


def seq_lp(model: Any, prompt: str, completion: str) -> torch.Tensor:
    """Sum of log p(completion_t | prompt, completion_<t), float64, by a plain loop."""
    ids = ids_of(prompt + completion)
    n = len(prompt)
    total = torch.zeros((), dtype=torch.float64)
    logits = model(input_ids=torch.tensor([ids])).logits[0].double()
    for t in range(max(n, 1), len(ids)):
        total = total + torch.log_softmax(logits[t - 1], -1)[ids[t]]
    return total


def dpo_eq7(
    policy: Sequence[tuple[float, float]], reference: Sequence[tuple[float, float]], beta: float
) -> float:
    """DPO's loss (arXiv 2305.18290 Eq. 7) from (chosen, rejected) sequence log-probabilities."""
    import math

    total = 0.0
    for (pw, pl), (rw, rl) in zip(policy, reference, strict=True):
        z = beta * ((pw - pl) - (rw - rl))
        total += -math.log(1.0 / (1.0 + math.exp(-z)))
    return total / len(policy)
