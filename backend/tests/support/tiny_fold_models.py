"""Two tiny decoder shapes for feature 026's fold tests, written with numpy (no torch).

``llama``: untied (``lm_head.weight``), no post-block norm. ``gemma2``: tied (no ``lm_head``),
``post_attention_layernorm`` beside ``pre_feedforward_layernorm`` and a
``post_feedforward_layernorm`` - the post-block normalisation FR-026.5 names. Tensor NAMES are the
Hugging Face modules' own, so :class:`training.runtypes.fold.ModelFacts` reads them as it reads a
real checkpoint; the values are seeded random float32.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

D, FF, VOCAB, LAYERS = 16, 32, 40, 3


def tensors(shape: str, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {"model.embed_tokens.weight": rng.normal(size=(VOCAB, D))}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        out[p + "self_attn.q_proj.weight"] = rng.normal(size=(D, D))
        out[p + "self_attn.o_proj.weight"] = rng.normal(size=(D, D))
        out[p + "mlp.up_proj.weight"] = rng.normal(size=(FF, D))
        out[p + "mlp.down_proj.weight"] = rng.normal(size=(D, FF))
        out[p + "input_layernorm.weight"] = np.ones(D)
        out[p + "post_attention_layernorm.weight"] = np.ones(D)
        if shape == "gemma2":
            out[p + "pre_feedforward_layernorm.weight"] = np.ones(D)
            out[p + "post_feedforward_layernorm.weight"] = np.ones(D)
    out["model.norm.weight"] = np.ones(D)
    if shape == "llama":
        out["lm_head.weight"] = rng.normal(size=(VOCAB, D))
    return {k: v.astype(np.float32) for k, v in out.items()}


def write(directory: Path, shape: str, seed: int = 0) -> Path:
    from wsp.weight_ops.st_io import write_safetensors
    from wsp.weight_ops.tensor import from_array

    directory.mkdir(parents=True, exist_ok=True)
    write_safetensors(
        directory / "model.safetensors",
        {k: from_array(v) for k, v in tensors(shape, seed).items()},
    )
    config = {
        "model_type": "llama" if shape == "llama" else "gemma2",
        "hidden_size": D,
        "num_hidden_layers": LAYERS,
        "vocab_size": VOCAB,
        "tie_word_embeddings": shape == "gemma2",
        "torch_dtype": "float32",
    }
    (directory / "config.json").write_text(json.dumps(config), "utf-8")
    return directory
