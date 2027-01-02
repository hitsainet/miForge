"""A tensor-returning toy tokenizer and an acquired-model stand-in for generation tests.

``AcquiredModelHandle.generate`` calls ``tokenizer(prompt, return_tensors="pt").to(device)``
and ``module.generate(...)``; ``enh018.Tok`` returns plain lists, so this subclass wraps them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import BatchEncoding

from tests.support.enh018 import Tok, ids_of


class TensorTok(Tok):
    def __call__(self, text: str, add_special_tokens: bool = False, **_: Any) -> Any:
        ids = ids_of(text) or [1]
        return BatchEncoding(
            {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids))}
        )

    def save_pretrained(self, directory: Any, **_: Any) -> None:
        """For the run-end checkpoint: a toy tokenizer has one file to write."""
        from pathlib import Path

        Path(directory, "tokenizer_config.json").write_text('{"toy": "per-character"}')


@dataclass
class Acquired:
    """What ``bind_acquired_model`` wraps: ``module``, ``tokenizer`` and ``record``."""

    module: Any
    tokenizer: Any
    record: Any = None
