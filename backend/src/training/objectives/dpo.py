"""A direct preference objective  (R-02.6: *"DPO or equivalent"*).

The loss is ``-log sigmoid(beta * ((policy margin) - (reference margin)))`` over a batch of
chosen/rejected pairs, where a *margin* is the sequence log-probability of the chosen
continuation minus the rejected one.

## The reference source is configuration, is recorded, and is refused when absent

BRD-02 §9 leaves **how** open - *"keep a frozen copy in CPU RAM (128 GB is plenty) and
compute reference logprobs there, or cache reference logprobs per batch before the run?"* -
and leaving a choice open is not leaving it absent. Since feature 028 both beta and the
reference are on the run definition (``signal_source.dpo``) and the reference is a bound
object on the batch (:mod:`training.objectives.reference`, three realisations); what was in
force is on **every batch record**: a DPO loss figure is comparable with another only when both
say what they were measured against. The loss is Eq. 7 of arXiv 2305.18290 with sequence sums.

**Without a reference this is not a preference objective at all** - it degenerates to
preferring the chosen continuation unconditionally - and it would still produce a falling
loss. Hence the refusals rather than a default.

**The frozen-copy option's cost must be measured on this node**: both PCIe links here are
**x4** (Gen4 ≈ 7.9 GB/s, Gen3 ≈ 3.9), so an estimate taken from an x16 figure is wrong by
three to six times (ADR-024).
"""

from __future__ import annotations

from typing import Any

from core.errors import refuse
from training.objectives.base import device_of, require_examples, torch_module
from training.objectives.reference import (  # noqa: F401 - moved here from this module
    AdapterDisabledReference,
    FrozenCopyReference,
    PrecomputedReference,
)
from training.objectives.tokenize import IGNORE_INDEX, encode_example
from training.signals.base import PreferenceExample

NAME = "dpo"


def resolve_reference(source: str) -> Any:
    """The reference for a configured source **when it can be built from nothing**.

    Only ``precomputed`` can: a frozen copy is bound by the run (``tasks.bind_reference``)
    from the starting weights, never constructed here, so asking for one refuses.
    """
    if source == "precomputed":
        return PrecomputedReference()
    if source == "frozen_copy":
        raise refuse(
            "dpo_reference_model_unavailable",
            "A frozen-copy reference is bound by the run from its starting weights before "
            "step 1; it cannot be built from a name. Taking it from the model as it is now "
            "would compare the policy with itself.",
        )
    raise refuse(
        "dpo_reference_source_unknown",
        f"Reference source {source!r} is neither 'frozen_copy' nor 'precomputed'. Refusing "
        f"rather than choosing one: the two have different costs and different failure "
        f"modes, and the batch records which was used.",
        source=source,
        options=["frozen_copy", "precomputed"],
    )


def sequence_logprob(
    model: Any, tokenizer: Any, prompt: str, completion: str, *, per_token: bool = False
) -> Any:
    """The total log-probability of ``completion`` given ``prompt``, under ``model``.

    Masked to the completion's positions **always**, whatever the SFT masking policy says:
    a preference is about the continuation, and including the prompt's log-probability
    would make two pairs with the same continuations but different prompts incomparable.

    Inputs are built on the model's device (FR-028.3, N-04). ``per_token`` returns the masked
    vector of completion-token log-probabilities (GRPO's KL term); the sum is the default.
    """
    torch = torch_module()
    input_ids, labels = encode_example(tokenizer, prompt, completion, policy="completion_only")
    device = device_of(model)
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    label_tensor = torch.tensor([labels], dtype=torch.long, device=device)
    outputs = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    logits = getattr(outputs, "logits", outputs)
    log_probs = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
    targets = label_tensor[:, 1:]
    keep = targets != IGNORE_INDEX
    gathered = log_probs.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    if per_token:
        return gathered[keep]
    return (gathered * keep).sum()


class DirectPreference:
    """``dpo``: the direct preference objective over a batch of pairs."""

    name = NAME

    def loss(self, model: Any, batch: Any) -> Any:
        """The scalar preference loss. ``backward()`` is the step's."""
        examples = require_examples(batch, PreferenceExample, NAME)
        source = getattr(batch, "reference_source", None)
        if not isinstance(source, str) or not source:
            raise refuse(
                "dpo_reference_source_absent",
                "This batch names no reference-logprob source, so there is nothing for the "
                "preference term to be measured against. It is recorded on every batch "
                "precisely so this cannot be decided here: without a reference the "
                "objective degenerates to preferring the chosen continuation "
                "unconditionally, and the loss still falls.",
                objective=NAME,
            )
        beta = batch.beta
        if beta is None:
            raise refuse(
                "dpo_beta_absent",
                "This DPO batch carries no beta. beta comes from the run definition "
                "(signal_source.dpo.beta) through pre-flight; a batch without it was "
                "assembled by something that skipped that check, and a default here would "
                "train with a strength nobody chose (F-03).",
                objective=NAME,
            )
        reference = batch.reference
        if reference is None:
            raise refuse(
                "dpo_reference_model_unavailable",
                "This DPO batch carries no bound reference. The run binds one after "
                "prepare (tasks.bind_reference); without it the objective would compare the "
                "policy with itself.",
                objective=NAME,
                reference_source=source,
            )
        tokenizer = batch.tokenizer
        beta = float(beta)

        torch = torch_module()
        margins = []
        for example in examples:
            policy_chosen = sequence_logprob(model, tokenizer, example.prompt, example.chosen)
            policy_rejected = sequence_logprob(model, tokenizer, example.prompt, example.rejected)
            reference_chosen, reference_rejected = reference.for_pair(example, tokenizer)
            margins.append(
                (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
            )
        stacked = torch.stack([torch.as_tensor(margin) for margin in margins])
        # -log sigmoid(beta * margin), in the numerically stable form torch provides. The
        # naive `-log(sigmoid(x))` underflows to inf for a confidently-wrong pair, which
        # poisons the whole batch's mean with no indication of which pair did it.
        return -torch.nn.functional.logsigmoid(beta * stacked).mean()


OBJECTIVE = DirectPreference()
