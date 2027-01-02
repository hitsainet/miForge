"""The computed memory budget  (R-02.42), pulled forward into F1 by operator decision.

**Whose file this is, and why it is here now.** R-02.42 belongs to F8, which PPRD section 6
places two waves after F1, and F1 is the feature that *allocates*. F1's own open question
OQ-1 put the ordering to the operator: either the estimator moves forward, or F1 ships a
pass-through and an allocator error is possible until F8 lands. **The operator pulled it
forward (2026-10-14.)** The seam is unchanged - this class implements
:class:`training.budget.BudgetGuard` exactly as declared, binds in
:mod:`services.acquisition`, and F8's work at this seam becomes *confirm, not rebuild*.

## Estimated from the architecture config, before anything is instantiated

R-02.42 as corrected on 2026-10-13 reads *"from the architecture config, before
``instantiate``"*. The original wording estimated from *"the resident model's parameter
count"*, and **a from-scratch run has no resident model to measure** - so the guard fired
too late for the run type that most needs it. Hence two inputs, exactly one of which is
present: a count (a load, read from the weight headers) or a config (a creation, read from
JSON). Neither is a refusal, not a pass.

## What is counted, and the one number that is a range

BRD-02 section 6's worked example for LFM2 1.2B full-parameter is the calibration:
gradients 2.4 GB, FP32 master 4.8 GB, 8-bit AdamW states 2.4 GB, checkpointed activations
1-3 GB. The first three are arithmetic in the parameter count. **Activations are not** -
they depend on sequence length, batch size and what the model recomputes, so they are a
*range* here and the refusal quotes the range rather than a false point estimate. ADR-012:
every number names its scale and sample.

**The ceiling is not hard-coded.** Section 6's ~2B ceiling was demoted to a worked example
on 2026-10-12 precisely so this computation governs instead, so the limit is the card's
**actually free** memory as ``nvidia-smi`` reports it, read at submit.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from core import worker_memory
from core.errors import refuse
from core.gpu import Device
from training import activation_budget
from training.acquisition.base import AcquisitionSpec
from training.budget import require_exactly_one_input
from training.run_config import RunConfig

log = logging.getLogger(__name__)

#: Bytes per parameter, per component, for a full-parameter update (BRD-02 section 6).
#:
#: ``weights`` is 2 because R-02.46 admits only FP16/BF16 (the dtype gate enforces it), and
#: ``gradients`` matches the weights' dtype. ``master`` is the FP32 copy R-02.13 requires
#: *in miForge's process*. The optimizer's two moments are 1 byte each at 8-bit and 4 each
#: at 32-bit - which is the whole reason the precision is configurable and recorded.
BYTES_WEIGHTS = 2
BYTES_GRADIENTS = 2
BYTES_FP32_MASTER = 4
OPTIMIZER_STATE_BYTES: Mapping[str, int] = {"8bit": 2, "32bit": 8}

#: SUPERSEDED 2026-12-20 by :mod:`training.activation_budget`, which uses these same values
#: (``WEIGHT_RATIO_*``) only for a run with no ``max_tokens``. Kept for importers.
#: Activation range as a multiple of the parameter *bytes*, calibrated against section 6's
#: worked example: 1-3 GB against a 1.2B model's 2.4 GB of FP16 weights. A range, not a
#: point: gradient checkpointing is on (R-02.13), so this is recompute-bounded and depends
#: on sequence length and batch size, neither of which R-02.13 puts in the run config.
ACTIVATION_LOW_FACTOR = 0.4
ACTIVATION_HIGH_FACTOR = 1.25

#: Headroom left unclaimed. The allocator fragments, CUDA's own context costs hundreds of
#: megabytes, and the node's cards are **shared** with a serving process and an
#: interpretation process - none of the three requests ``nvidia.com/gpu``, so all three can
#: be resident at once (verified in this cluster's manifests, not assumed).
SAFETY_FRACTION = 0.90

GIB = 1024**3


@dataclass(frozen=True)
class BudgetEstimate:
    """A run's projected footprint, with the activation figure kept as a range."""

    param_count: int
    weights_bytes: int
    gradient_bytes: int
    master_bytes: int
    optimizer_state_bytes: int
    activation_low_bytes: int
    activation_high_bytes: int
    #: Where the parameter count came from: ``"weights"`` for a load, ``"config"`` for a
    #: creation. Recorded because an estimate from a config is a *derivation* and one from
    #: weight headers is a *measurement*, and a reader comparing two runs needs to know.
    basis: str
    #: A frozen reference copy of the starting weights (DPO/GRPO ``frozen_copy`` on a change or
    #: create run; FR-028.2, T15): ONE more weights term, 0 otherwise. Never a second master.
    reference_bytes: int = 0
    #: How the activation range was derived (formula or weight ratio), for the record.
    activation: activation_budget.ActivationEstimate | None = None

    @property
    def fixed_bytes(self) -> int:
        """Everything that does not depend on sequence length or batch size."""
        return (
            self.weights_bytes
            + self.gradient_bytes
            + self.master_bytes
            + self.optimizer_state_bytes
            + self.reference_bytes
        )

    @property
    def total_low_bytes(self) -> int:
        return self.fixed_bytes + self.activation_low_bytes

    @property
    def total_high_bytes(self) -> int:
        """**The figure the guard compares against.** The pessimistic end, deliberately.

        Admitting a run on its optimistic estimate means it dies in the allocator at some
        later step - after the lease, after acquisition, usually minutes in - which is the
        precise failure R-02.42 exists to prevent. Refusing a run that *might* have fitted
        costs the operator a retry with a smaller batch; admitting one that does not costs
        them the run.
        """
        return self.fixed_bytes + self.activation_high_bytes

    def as_record(self) -> dict[str, Any]:
        """The estimate, in GiB, for the run log and for a refusal's ``details``.

        GiB rather than bytes because this is read by a person deciding what to change, and
        **named** rather than positional so a reader does not have to know the order.
        """
        return {
            "param_count": self.param_count,
            "basis": self.basis,
            "weights_gib": round(self.weights_bytes / GIB, 2),
            "gradients_gib": round(self.gradient_bytes / GIB, 2),
            "fp32_master_gib": round(self.master_bytes / GIB, 2),
            "optimizer_states_gib": round(self.optimizer_state_bytes / GIB, 2),
            "activations_gib_low": round(self.activation_low_bytes / GIB, 2),
            "activations_gib_high": round(self.activation_high_bytes / GIB, 2),
            "total_gib_low": round(self.total_low_bytes / GIB, 2),
            "total_gib_high": round(self.total_high_bytes / GIB, 2),
            **({} if self.activation is None else self.activation.as_record()),
            # Only when a frozen reference copy is counted (FR-028.2), so the budget preview's
            # answer keeps its shape for every other run.
            **(
                {"reference_copy_gib": round(self.reference_bytes / GIB, 2)}
                if self.reference_bytes
                else {}
            ),
        }


def parameter_count_from_config(config: Mapping[str, Any]) -> int:
    """Estimate a transformer's parameter count from its architecture config.

    The standard decoder-only arithmetic, from the fields every Hugging Face config carries:
    embeddings, then per layer the attention projections and the MLP, then the output head.

    **Refuses on a config that does not state its shape.** ADR-018 again: a default hidden
    size would produce a confident estimate of a model that does not exist, and the guard's
    whole value is that its answer is about *this* architecture.
    """
    hidden = _positive_int(config, ("hidden_size", "n_embd", "d_model"))
    layers = _positive_int(config, ("num_hidden_layers", "n_layer", "num_layers"))
    vocab = _positive_int(config, ("vocab_size",))
    intermediate = _optional_positive_int(config, ("intermediate_size", "n_inner", "ffn_dim"))
    if intermediate is None:
        # The near-universal ratio when a config omits it. Stated as a documented fallback
        # for one derived field rather than for a *dimension*: omitting `intermediate_size`
        # is ordinary, omitting `hidden_size` means the config does not describe a model.
        intermediate = 4 * hidden

    heads = _optional_positive_int(config, ("num_attention_heads", "n_head")) or 1
    kv_heads = _optional_positive_int(config, ("num_key_value_heads",)) or heads
    head_dim = max(1, hidden // heads)

    intermediate = _adjusted_ff_dim(config, intermediate)

    # Attention: q is hidden x hidden; k and v are hidden x (kv_heads * head_dim), which is
    # what makes grouped-query attention cheaper and is why kv_heads is read separately -
    # assuming kv_heads == heads overstates a GQA model by a wide margin.
    attention = hidden * hidden + 2 * hidden * (kv_heads * head_dim) + hidden * hidden
    if config.get("model_type") == "lfm2":
        # LFM2 normalises q and k per head (transformers ``Lfm2Attention``: q_layernorm and
        # k_layernorm are ``Lfm2RMSNorm(head_dim)``).
        attention += 2 * head_dim
    mlp = 3 * hidden * intermediate  # gate, up, down: the SwiGLU shape modern models use
    norms = 2 * hidden

    # A hybrid model lists each layer's kind in ``layer_types``. A ``conv`` layer is priced
    # as transformers' ``Lfm2ShortConv``: in_proj hidden -> 3*hidden, out_proj hidden ->
    # hidden, and a depthwise Conv1d of ``conv_L_cache`` taps per channel, biases only when
    # ``conv_bias``. Every other kind, and a config without the list, is an attention layer.
    layer_types = config.get("layer_types")
    conv_layers = 0
    if isinstance(layer_types, list | tuple) and len(layer_types) == layers:
        conv_layers = sum(1 for kind in layer_types if kind == "conv")
    conv = 0
    if conv_layers:
        taps = _optional_positive_int(config, ("conv_L_cache",)) or 3
        conv_bias = _is_truthy(config.get("conv_bias"))
        conv = (
            hidden * 3 * hidden
            + hidden * hidden
            + hidden * taps
            + ((3 * hidden + hidden + hidden) if conv_bias else 0)
        )
    attention_layers = layers - conv_layers
    blocks = attention_layers * attention + conv_layers * conv + layers * (mlp + norms)

    embeddings = vocab * hidden
    # ``tie_embedding`` is LFM2's name for the flag; transformers' ``Lfm2Config`` maps it onto
    # ``tie_word_embeddings`` (``kwargs.pop("tie_embedding", ...)``).
    tied = config.get("tie_word_embeddings", config.get("tie_embedding"))
    head = 0 if _is_truthy(tied) else vocab * hidden

    return embeddings + blocks + hidden + head


def _adjusted_ff_dim(config: Mapping[str, Any], intermediate: int) -> int:
    """The MLP width a model actually builds when its config asks for auto-adjustment.

    transformers ``Lfm2MLP.__init__`` (models/lfm2/modeling_lfm2.py, 5.20.2): with
    ``block_auto_adjust_ff_dim`` the width is ``int(2 * intermediate / 3)``; with a
    ``block_ffn_dim_multiplier`` it is then multiplied and rounded up to a multiple of
    ``block_multiple_of``. LFM2.5-1.2B: 12288 -> 8192.
    """
    if not _is_truthy(config.get("block_auto_adjust_ff_dim")):
        return intermediate
    adjusted = int(2 * intermediate / 3)
    multiplier = config.get("block_ffn_dim_multiplier")
    if multiplier is not None and not isinstance(multiplier, bool):
        adjusted = int(multiplier * adjusted)
        multiple = _optional_positive_int(config, ("block_multiple_of",)) or 1
        adjusted = multiple * ((adjusted + multiple - 1) // multiple)
    return adjusted


def _positive_int(config: Mapping[str, Any], names: tuple[str, ...]) -> int:
    value = _optional_positive_int(config, names)
    if value is None:
        raise refuse(
            "architecture_config_invalid",
            f"The architecture config states none of {list(names)}, so the run's memory "
            f"footprint cannot be estimated. Refusing before any allocation rather than "
            f"assuming a dimension - a guessed size produces a confident estimate of a "
            f"model that does not exist.",
            field=names[0],
        )
    return value


def _optional_positive_int(config: Mapping[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        value = config.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
    return None


def _is_truthy(value: Any) -> bool:
    return bool(value) and value is not None


def estimate(
    spec: AcquisitionSpec, cfg: RunConfig, *, reference_copy: bool = False
) -> BudgetEstimate:
    """The projected footprint of ``spec`` under ``cfg`` (R-02.42).

    ``reference_copy`` adds one weights term for a frozen reference held beside the policy
    (FR-028.2; ``training.objectives.reference.needs_reference_copy``).

    Raises:
        Refusal: ``budget_spec_ambiguous`` / ``budget_spec_incomplete`` from
            :func:`training.budget.require_exactly_one_input`, before any arithmetic.
    """
    require_exactly_one_input(spec)

    config = spec.architecture_config
    if config is not None:
        params = parameter_count_from_config(config)
        basis = "config"
    else:
        # `require_exactly_one_input` has established exactly one is present, so a None
        # here would be a bug in that function rather than a possible state.
        assert spec.param_count is not None
        params = spec.param_count
        basis = "weights"

    state_bytes = OPTIMIZER_STATE_BYTES[cfg.optimizer_state_precision]
    weights = params * BYTES_WEIGHTS
    activations = activation_budget.estimate(
        architecture_config=config,
        max_tokens=cfg.max_tokens,
        batch_size=cfg.batch_size,
        weights_bytes=weights,
        dtype_bytes=BYTES_WEIGHTS,
    )
    return BudgetEstimate(
        param_count=params,
        weights_bytes=weights,
        gradient_bytes=params * BYTES_GRADIENTS,
        master_bytes=params * BYTES_FP32_MASTER,
        optimizer_state_bytes=params * state_bytes,
        # Scaled by the *effective* batch size relative to one, because accumulation
        # trades activations for steps: four micro-batches of 2 hold the activations of 2,
        # not of 8. `batch_size` alone is what is resident at once.
        activation_low_bytes=activations.low_bytes,
        activation_high_bytes=activations.high_bytes,
        basis=basis,
        activation=activations,
        reference_bytes=weights if reference_copy else 0,
    )


class ComputedBudgetGuard:
    """R-02.42's guard: refuse a run that will not fit, **before any allocation**.

    Args:
        device: the card the run is pinned to, already resolved by ``core.gpu`` at submit.
            Passed in rather than resolved here so the device is resolved **once** per
            submit - and so this guard never names a device of its own, which is what keeps
            the hard-coded-GPU ratchet's allowlist empty (ADR-008, foundation 1.6).
        safety_fraction: how much of the free memory may be claimed.
    """

    name = "computed"

    def __init__(
        self,
        device: Device,
        *,
        safety_fraction: float = SAFETY_FRACTION,
        reference_copy: bool = False,
        estimator: Callable[[AcquisitionSpec, RunConfig], Any] | None = None,
    ) -> None:
        self.device = device
        self.safety_fraction = safety_fraction
        #: The run type's own estimate, when it is not a full-parameter one. An adapter run
        #: passes F8's ``adapter_budget.estimate`` here (FR-008.12): frozen base weights plus
        #: the adapter's gradients, master copy and optimizer states. ``None`` is the
        #: full-parameter :func:`estimate`.
        self.estimator = estimator
        #: Whether the run holds a frozen reference copy (FR-028.2, T15).
        self.reference_copy = reference_copy
        #: Every call, for the ordering test that asserts the guard ran before `acquire()`.
        self.calls: list[tuple[AcquisitionSpec, RunConfig]] = []

    def check(self, spec: AcquisitionSpec, cfg: RunConfig) -> None:
        """Refuse ``budget_exceeded``, naming the estimate **and** the free figure."""
        self.calls.append((spec, cfg))
        projection: Any = (
            self.estimator(spec, cfg)
            if self.estimator is not None
            else estimate(spec, cfg, reference_copy=self.reference_copy)
        )

        free = self.device.free_memory_bytes
        if free is None:
            # The card's free memory is unknown. **Refused, not permitted**: this guard's
            # entire purpose is to compare against a real number, and "I could not read the
            # limit, so I allowed it" is the pass-through failure wearing the estimator's
            # name.
            raise refuse(
                "budget_unknown_capacity",
                f"The free memory on {self.device.uuid} could not be read, so the run's "
                f"projected {projection.as_record()['total_gib_high']} GiB cannot be "
                f"compared with anything. Refusing rather than admitting an unmeasured run.",
                gpu_uuid=self.device.uuid,
                estimate=projection.as_record(),
            )

        allowed = int(free * self.safety_fraction)
        reference_bytes = getattr(projection, "reference_bytes", 0)
        if (
            reference_bytes
            and projection.total_high_bytes > allowed
            and projection.total_high_bytes - reference_bytes <= allowed
        ):
            raise refuse(
                "dpo_reference_budget_exceeded",
                f"This run fits on {self.device.name} ({self.device.uuid}) without its frozen "
                f"reference copy and not with it: the copy adds "
                f"{projection.as_record()['reference_copy_gib']} GiB, for "
                f"{projection.as_record()['total_gib_high']} GiB against "
                f"{round(allowed / GIB, 2)} GiB claimable. Use reference 'precomputed', an "
                f"adapter run (its reference is the base with the adapter disabled), or a "
                f"smaller batch.",
                gpu_uuid=self.device.uuid,
                claimable_gib=round(allowed / GIB, 2),
                estimate=projection.as_record(),
            )
        if projection.total_high_bytes > allowed:
            # 2026-12-24 (defect 6): free memory alone cannot say WHO holds the rest, and the
            # usual holder is miForge's own worker (15.8 GB after a save-base task, live). Each
            # worker reports its held CUDA memory; the refusal names it and how to release it.
            held = worker_memory.held_on(self.device.uuid)
            raise refuse(
                "budget_exceeded",
                f"This run projects {projection.as_record()['total_gib_low']}-"
                f"{projection.as_record()['total_gib_high']} GiB on "
                f"{self.device.name} ({self.device.uuid}), which has "
                f"{round(free / GIB, 2)} GiB free - {round(allowed / GIB, 2)} GiB of it "
                f"claimable after headroom.{worker_memory.held_sentence(held)} Reduce "
                f"batch_size, or use a smaller model. Refusing before any allocation.",
                gpu_uuid=self.device.uuid,
                free_gib=round(free / GIB, 2),
                claimable_gib=round(allowed / GIB, 2),
                estimate=projection.as_record(),
                worker_held=[
                    {
                        "reporter": h["reporter"],
                        "reserved_gib": round(h["reserved_bytes"] / GIB, 2),
                        "allocated_gib": round(h["allocated_bytes"] / GIB, 2),
                        "busy": bool(h.get("busy")),
                        "task": h.get("task"),
                    }
                    for h in held
                ],
            )

        log.info(
            "budget check passed",
            extra={
                "code": "budget_ok",
                "gpu_uuid": self.device.uuid,
                "free_gib": round(free / GIB, 2),
                **projection.as_record(),
            },
        )
