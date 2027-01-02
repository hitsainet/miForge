"""Turning examples into token ids and labels  (FR-002.8; ADR-018).

**The masking policy is applied here, from the value on the batch** - never from a module
default - so the record and the computation cannot disagree. R-02.4 says *"next-token
cross-entropy (supervised fine-tuning)"* and **says nothing about masking**, while the
choice changes the objective: a prompt/completion or chat example trained over the whole
sequence teaches the model to produce **prompts** as well as answers.

Everything in this module is **pure Python over a tokenizer** - no tensors - which is what
lets the masking policy be asserted exhaustively with no GPU and no ``torch`` (ADR-023).

``IGNORE_INDEX`` is -100 because that is ``torch.nn.functional.cross_entropy``'s own
default ``ignore_index``; stating it as a constant rather than relying on the default keeps
the masked positions visible in the labels a test reads.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from core.canonical import sha256_of
from core.errors import Refusal, refuse

IGNORE_INDEX = -100

#: The run's ``max_tokens`` (operator decision 2026-12-20), set for the whole run by
#: :func:`sequence_bound` in ``training.run_driver``. A context variable rather than an
#: argument because every path that encodes - the SFT loss, DPO/GRPO's policy log-probs,
#: the frozen and precomputed references, in-run evaluation - must truncate identically, and
#: threading one argument through all of them is how one of them would be missed.
_SEQUENCE_BOUND: ContextVar[int | None] = ContextVar("miforge_sequence_bound", default=None)


@contextmanager
def sequence_bound(max_tokens: int | None) -> Iterator[None]:
    """Truncate every encoded row to ``max_tokens`` inside this block (``None``: no bound)."""
    token = _SEQUENCE_BOUND.set(max_tokens)
    try:
        yield
    finally:
        _SEQUENCE_BOUND.reset(token)


def current_sequence_bound() -> int | None:
    """The bound in force, or ``None``."""
    return _SEQUENCE_BOUND.get()


def truncate(
    input_ids: list[int], labels: list[int], *, prompt_length: int = 0
) -> tuple[list[int], list[int]]:
    """``(input_ids, labels)`` cut to the bound in force.

    A prompt/completion row (``prompt_length > 0``) loses prompt tokens from the LEFT first,
    so the completion - the training target - survives as long as it can; then the end is
    cut. A chat row is cut at the end. A row whose cut leaves no labelled position is
    refused ``example_truncated_to_no_target`` rather than trained on as a zero-signal row.
    """
    bound = _SEQUENCE_BOUND.get()
    if bound is None or len(input_ids) <= bound:
        return input_ids, labels
    excess = len(input_ids) - bound
    drop = min(excess, max(0, prompt_length - 1))
    if drop:
        input_ids, labels = input_ids[drop:], labels[drop:]
    input_ids, labels = input_ids[:bound], labels[:bound]
    if all(label == IGNORE_INDEX for label in labels):
        raise refuse(
            "example_truncated_to_no_target",
            f"Truncating a row to max_tokens={bound} left no labelled token in it, so it "
            f"would carry no training signal. Raise max_tokens or shorten the row.",
            max_tokens=bound,
        )
    return input_ids, labels


def encode_text(tokenizer: Any, text: str) -> list[int]:
    """``text`` as token ids, through the tokenizer's own ``encode``.

    Special tokens are **off**: an example is assembled from a prompt and a completion, and
    letting the tokenizer add a BOS to each half would put one in the middle of the
    sequence - which trains the model to emit it there.
    """
    if tokenizer is None:
        raise refuse(
            "tokenizer_unavailable",
            "This batch carries no tokenizer, so its examples cannot be encoded. The "
            "tokenizer travels with the batch because the masking policy is applied where "
            "the loss is computed and because a chat template's identity belongs on the "
            "record.",
        )
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        raise refuse(
            "tokenizer_unsupported",
            f"{type(tokenizer).__name__} offers no encode(), so this batch cannot be "
            f"tokenised. Refusing rather than falling back to splitting on whitespace: "
            f"a different tokenisation is a different training example.",
            tokenizer=type(tokenizer).__name__,
        )
    ids = encode(text, add_special_tokens=False)
    return [int(value) for value in ids]


def render_messages(tokenizer: Any, messages: Sequence[Any]) -> tuple[str, str | None]:
    """Chat messages as text, plus **the template's identity**.

    Two runs rendered by different chat templates are not the same run, so the template is
    hashed and recorded. Refused rather than concatenated by hand when the tokenizer has no
    template: hand-rolling a chat format produces text the model was never trained to read,
    and the loss falls anyway.
    """
    apply = getattr(tokenizer, "apply_chat_template", None)
    template = getattr(tokenizer, "chat_template", None)
    # BOTH conditions. Every real `transformers` tokenizer HAS `apply_chat_template` - it is
    # a base-class method - and raises a bare `ValueError` when no template is set. Checking
    # the method alone made this refusal unreachable for every real tokenizer (4.x and 5.x
    # alike; found 2026-10-18 during the transformers 5 upgrade), so a template-less
    # tokenizer failed with a library message and no refusal code.
    if apply is None or (hasattr(tokenizer, "chat_template") and not template):
        raise refuse(
            "chat_template_unavailable",
            "This part declares chat-formatted messages and the tokenizer has no chat "
            "template, so there is no faithful way to render them. Refusing rather than "
            "concatenating the turns: an invented chat format is text the model was never "
            "trained to read, and the loss falls regardless.",
        )
    text = apply(list(messages), tokenize=False, add_generation_prompt=False)
    identity = None if not isinstance(template, str) else sha256_of(template)
    return str(text), identity


def encode_messages(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    policy: str,
    row: str | None = None,
) -> tuple[list[int], list[int]]:
    """``(input_ids, labels)`` for one chat row: **assistant turns only** under
    ``completion_only`` (FR-028.16, E16; FTID §4).

    With ``x = encode(render(m))`` and, for each assistant message ``i``,
    ``s_i = |encode(render(m[:i], generation prompt))|`` and ``e_i = |encode(render(m[:i+1]))|``,
    the labels are ``x[t]`` for ``t`` in the union of ``[s_i, e_i)`` and ``IGNORE_INDEX``
    elsewhere. Both prefixes must encode to a prefix of ``x``; a template that renders an
    earlier turn differently once a later one exists is refused
    (``template_not_prefix_stable``, naming ``row``) rather than labelled at the wrong
    positions. ``whole_sequence`` labels every position and is byte-identical to the encoding
    before ENH-018 (the rendered text, encoded once); it does not need the spans, so it does
    not run the check.

    Keyword-only after ``messages`` so ENH-007 feature 032 can add its ``image`` argument
    without moving a caller.
    """
    text, _identity = render_messages(tokenizer, messages)
    input_ids = encode_text(tokenizer, text)
    if not input_ids:
        raise refuse(
            "example_empty_completion",
            "A chat row renders to no tokens, so it carries no training signal at all. "
            "Refusing rather than training on a zero-length target.",
            row=row,
        )
    if policy == "whole_sequence":
        return truncate(input_ids, list(input_ids))
    if policy != "completion_only":
        raise _unknown_policy(policy)

    if messages and messages[0].get("role") == "assistant":
        # The first span would start at the render of NO messages, so the labels would begin
        # at token 0 and cover whatever the template puts before any turn. Refused rather
        # than guessing where the conversation's first reply starts (028 review round 1).
        raise refuse(
            "example_opens_with_assistant",
            f"Chat row {row!r} opens on an assistant turn, so there is no prompt before it "
            f"and its span cannot be told from the template's preamble. Start the "
            f"conversation with a system or user turn.",
            row=row,
        )
    labels = [IGNORE_INDEX] * len(input_ids)
    spans = 0
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        start = _stable_prefix_length(
            tokenizer, messages[:index], input_ids, generation=True, row=row
        )
        end = _stable_prefix_length(
            tokenizer, messages[: index + 1], input_ids, generation=False, row=row
        )
        for position in range(start, end):
            labels[position] = input_ids[position]
        spans += 1
    if spans == 0:
        raise refuse(
            "example_no_assistant_turn",
            f"Chat row {row!r} has no assistant turn, so under 'completion_only' there is "
            f"nothing to train on. Refusing rather than labelling the user's words: that "
            f"would teach the model to write the prompts.",
            row=row,
        )
    return truncate(input_ids, labels)


def _stable_prefix_length(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    full: Sequence[int],
    *,
    generation: bool,
    row: str | None,
) -> int:
    """``|encode(render(messages))|``, refusing unless those ids are a prefix of ``full``."""
    rendered = tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=generation
    )
    prefix = encode_text(tokenizer, str(rendered))
    if list(full[: len(prefix)]) != prefix:
        raise refuse(
            "template_not_prefix_stable",
            f"Chat row {row!r}: the chat template renders the first {len(messages)} "
            f"message(s) differently on their own than inside the whole conversation, so "
            f"the assistant spans cannot be located in the encoded row. Refusing rather "
            f"than labelling the wrong tokens: the loss would fall either way.",
            row=row,
            messages=len(messages),
            generation_prompt=generation,
        )
    return len(prefix)


def _unknown_policy(policy: str) -> Refusal:
    return refuse(
        "sft_masking_policy_unknown",
        f"Masking policy {policy!r} is not one of 'completion_only' or "
        f"'whole_sequence'. Refusing rather than picking one: the choice decides "
        f"whether the model is trained to produce prompts as well as answers, and no "
        f"loss curve says which happened.",
        policy=policy,
        options=["completion_only", "whole_sequence"],
    )


def encode_example(
    tokenizer: Any, prompt: str, completion: str, *, policy: str
) -> tuple[list[int], list[int]]:
    """``(input_ids, labels)`` for one supervised example under ``policy``.

    ``completion_only`` masks every prompt position with :data:`IGNORE_INDEX`;
    ``whole_sequence`` labels every position. **An unknown policy is refused** rather than
    treated as one of the two - a silently chosen policy changes the objective.

    The labels are **not** shifted here. ``cross_entropy`` is applied to the logits shifted
    by one in :mod:`training.objectives.sft`, which is where the model's output shape is
    known; shifting in both places is the commonest way to train a model one position off
    and never notice, because the loss still falls.
    """
    prompt_ids = encode_text(tokenizer, prompt) if prompt else []
    completion_ids = encode_text(tokenizer, completion)
    if not completion_ids:
        raise refuse(
            "example_empty_completion",
            "An example's completion encodes to no tokens, so it carries no training "
            "signal at all. Refusing rather than training on a zero-length target: it "
            "contributes nothing and dilutes the batch it is counted in.",
        )
    input_ids = [*prompt_ids, *completion_ids]
    if policy == "completion_only":
        labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)
    elif policy == "whole_sequence":
        labels = list(input_ids)
    else:
        raise _unknown_policy(policy)
    return truncate(input_ids, labels, prompt_length=len(prompt_ids))


def pad(
    sequences: Sequence[Sequence[int]], *, value: int
) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pad to the longest sequence, returning ``(padded, attention mask)``.

    Right rather than left because these are training examples, not generation prefixes,
    and the mask is returned beside the padding rather than derived later - a model given
    padded inputs and no mask attends to the padding and learns from it.
    """
    width = max((len(sequence) for sequence in sequences), default=0)
    padded = [[*sequence, *([value] * (width - len(sequence)))] for sequence in sequences]
    mask = [[1] * len(sequence) + [0] * (width - len(sequence)) for sequence in sequences]
    return padded, mask


def pad_token_id(tokenizer: Any) -> int:
    """A padding id, refusing when the tokenizer has none rather than inventing 0.

    Token 0 is a real token in most vocabularies. Padding with it and masking it out works
    - until something drops the mask, and then the model trains on whatever token 0 is.
    """
    for attribute in ("pad_token_id", "eos_token_id"):
        value = getattr(tokenizer, attribute, None)
        if isinstance(value, int):
            return value
    raise refuse(
        "tokenizer_has_no_pad_token",
        "This tokenizer declares neither a pad token nor an end-of-sequence token, so a "
        "batch of unequal lengths cannot be padded. Refusing rather than padding with id 0: "
        "token 0 is a real token in most vocabularies.",
    )
