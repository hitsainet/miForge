"""The activation term of R-02.42's estimate, from the architecture and the sequence bound.

Operator decision 2026-12-20 ("Measure, then refit"). Until then the activation term was a
constant multiple of the weight bytes (0.4-1.25x per sequence in the batch), calibrated on
one worked example for a 1.2B model. Scaled to an 8B base it priced a batch-1 LoRA run at
6-19 GiB of activations, which is a guess about sequence length the run definition never
stated.

## The formula

Pure arithmetic: no ``torch`` import, no CUDA call (ADR-023).

    layers_bytes = C * layers * hidden * max_tokens * batch * dtype_bytes
    logits_bytes = K * vocab * max_tokens * batch * 4

``C`` is the per-layer coefficient, in units of one ``hidden``-wide activation tensor per
token per layer. With gradient checkpointing on, the pass stores each layer's input (1) and
recomputes one layer at a time during backward, so ``C`` is small. With it off, each layer
keeps every intermediate (attention projections, the SwiGLU MLP's three
``intermediate``-wide tensors, norms), so ``C`` is an order of magnitude larger.
``K`` counts float32 copies of the logits (the logits, their log-softmax, and its
gradient). The logits are counted separately because for a large vocabulary (Llama-3:
128,256) they are comparable to every layer together.

## THE COEFFICIENTS ARE PROVISIONAL

``CHECKPOINTED_LAYER_COEFFICIENT_HIGH`` was refitted on 2026-12-22 from one measured run
(see the constant). The other values are still
**conservative** first readings from the published per-layer activation arithmetic for
transformer training (Korthikanti et al., 2022, "Reducing Activation Recomputation in Large
Transformer Models": about 34 bytes per token per hidden unit per layer at 16-bit without
recomputation, i.e. 17 in units of a 2-byte tensor), widened for SwiGLU's wider MLP. They are
meant to be replaced: every run now records its measured peak (``mf_runs.peak_memory_*``),
and ``scripts/refit_activation_coefficient.py`` fits ``C`` from those rows. A refit changes
the constants here; the guard reads nothing else.

## When ``max_tokens`` is unset

Nothing truncates a row then, so no sequence length is known and this formula has no input.
The estimate falls back to the pre-2026-12-20 weight-ratio range and labels the basis
``weight_ratio``, so an existing run definition is priced as it was. A run that wants the
formula sets ``max_tokens``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: Per-layer coefficient, gradient checkpointing ON. 1 for the stored layer input; the rest
#: covers the one layer being recomputed, amortised across layers, plus allocator slack.
#: HIGH refitted 2026-12-22 (was 6.0) by ``scripts/refit_activation_coefficient.py`` from ONE
#: measured run: calib-lfm25-act-1024d, LiquidAI/LFM2.5-1.2B-Instruct @ b9d816ab, LoRA r16,
#: max_tokens 1024, batch 1, peak_memory allocated 4,483,616,768 B (reserved 4,743,757,824).
#: fixed 2,458,121,728 B (1,170,340,608 params x 2 + adapter 117,440,512); unit 67,108,864;
#: K_high=4 logits copies 1,073,741,824. C = (4,483,616,768 - 2,458,121,728 - 1,073,741,824)
#: / 67,108,864 = 14.18; x MARGIN 1.15 = 16.31. LOW kept (the script fits only HIGH).
#: One run cannot separate C from K (K=2 would imply C ~22.2): a second calibration at
#: max_tokens=2048 is the follow-up.
CHECKPOINTED_LAYER_COEFFICIENT_LOW = 2.0
CHECKPOINTED_LAYER_COEFFICIENT_HIGH = 16.31
#: PROVISIONAL. Per-layer coefficient, gradient checkpointing OFF.
FULL_LAYER_COEFFICIENT_LOW = 17.0
FULL_LAYER_COEFFICIENT_HIGH = 34.0
#: PROVISIONAL. Float32 copies of the logits held at the loss.
LOGITS_COPIES_LOW = 2
LOGITS_COPIES_HIGH = 4
BYTES_LOGITS = 4

#: The pre-2026-12-20 range, kept for a run with no ``max_tokens``.
WEIGHT_RATIO_LOW = 0.4
WEIGHT_RATIO_HIGH = 1.25

#: Gradient checkpointing is always on (R-02.13, ``training.optimizer``): no run setting
#: turns it off. The formula takes the flag so its OFF branch is priced and refittable if a
#: setting is ever added.
GRADIENT_CHECKPOINTING = True


@dataclass(frozen=True)
class ActivationEstimate:
    low_bytes: int
    high_bytes: int
    #: ``"formula"`` or ``"weight_ratio"``.
    basis: str
    max_tokens: int | None
    gradient_checkpointing: bool

    def as_record(self) -> dict[str, Any]:
        return {
            "activation_basis": self.basis,
            "max_tokens": self.max_tokens,
            "gradient_checkpointing": self.gradient_checkpointing,
        }


def _dim(config: Mapping[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        value = config.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
    return None


def shape_of(config: Mapping[str, Any] | None) -> tuple[int, int, int] | None:
    """``(layers, hidden, vocab)`` from an architecture config, or ``None``."""
    if config is None:
        return None
    layers = _dim(config, ("num_hidden_layers", "n_layer", "num_layers"))
    hidden = _dim(config, ("hidden_size", "n_embd", "d_model"))
    vocab = _dim(config, ("vocab_size",))
    if layers is None or hidden is None or vocab is None:
        return None
    return layers, hidden, vocab


def layer_unit_bytes(
    *, layers: int, hidden: int, max_tokens: int, batch_size: int, dtype_bytes: int
) -> int:
    """``layers * hidden * max_tokens * batch * dtype_bytes``: what ``C`` multiplies."""
    return layers * hidden * max_tokens * batch_size * dtype_bytes


def logits_unit_bytes(*, vocab: int, max_tokens: int, batch_size: int) -> int:
    """One float32 copy of the logits: what ``K`` multiplies."""
    return vocab * max_tokens * batch_size * BYTES_LOGITS


def estimate(
    *,
    architecture_config: Mapping[str, Any] | None,
    max_tokens: int | None,
    batch_size: int,
    weights_bytes: int,
    dtype_bytes: int,
    gradient_checkpointing: bool = GRADIENT_CHECKPOINTING,
) -> ActivationEstimate:
    """The activation range for one step.

    The formula when ``max_tokens`` is set and the config states layers, hidden and vocab;
    otherwise the weight-ratio range, labelled as such.
    """
    shape = shape_of(architecture_config)
    if max_tokens is None or shape is None:
        return ActivationEstimate(
            low_bytes=int(weights_bytes * WEIGHT_RATIO_LOW * batch_size),
            high_bytes=int(weights_bytes * WEIGHT_RATIO_HIGH * batch_size),
            basis="weight_ratio",
            max_tokens=max_tokens,
            gradient_checkpointing=gradient_checkpointing,
        )
    layers, hidden, vocab = shape
    unit = layer_unit_bytes(
        layers=layers,
        hidden=hidden,
        max_tokens=max_tokens,
        batch_size=batch_size,
        dtype_bytes=dtype_bytes,
    )
    logits = logits_unit_bytes(vocab=vocab, max_tokens=max_tokens, batch_size=batch_size)
    if gradient_checkpointing:
        c_low, c_high = CHECKPOINTED_LAYER_COEFFICIENT_LOW, CHECKPOINTED_LAYER_COEFFICIENT_HIGH
    else:
        c_low, c_high = FULL_LAYER_COEFFICIENT_LOW, FULL_LAYER_COEFFICIENT_HIGH
    return ActivationEstimate(
        low_bytes=int(c_low * unit + LOGITS_COPIES_LOW * logits),
        high_bytes=int(c_high * unit + LOGITS_COPIES_HIGH * logits),
        basis="formula",
        max_tokens=max_tokens,
        gradient_checkpointing=gradient_checkpointing,
    )


def fit_layer_coefficient(
    *,
    peak_bytes: int,
    fixed_bytes: int,
    architecture_config: Mapping[str, Any],
    max_tokens: int,
    batch_size: int,
    dtype_bytes: int,
    logits_copies: float = LOGITS_COPIES_HIGH,
) -> float | None:
    """``C`` implied by one measured peak: ``(peak - fixed - K * logits) / unit``.

    ``None`` when the config lacks a dimension. Used by ``scripts/refit_activation_coefficient.py``.
    """
    shape = shape_of(architecture_config)
    if shape is None:
        return None
    layers, hidden, vocab = shape
    unit = layer_unit_bytes(
        layers=layers,
        hidden=hidden,
        max_tokens=max_tokens,
        batch_size=batch_size,
        dtype_bytes=dtype_bytes,
    )
    logits = logits_unit_bytes(vocab=vocab, max_tokens=max_tokens, batch_size=batch_size)
    return (peak_bytes - fixed_bytes - logits_copies * logits) / unit
