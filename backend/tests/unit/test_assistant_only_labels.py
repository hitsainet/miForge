"""Assistant-only labels for chat rows  (FR-028.16; E16, operator-confirmed Q-OP-14; FTID §4).

Before ENH-018 a ``messages`` row was rendered to one string with ``prompt=""``, so under
``completion_only`` every user and system token was trained on. Now the loss labels the union
of assistant spans ``[s_i, e_i)``, where ``s_i`` is the encoded length of the conversation
before turn ``i`` with the generation prompt and ``e_i`` the encoded length through turn ``i``.

Controls (FTASKS 7.4): ``prompt=""`` back for chat rows (the loss calls ``encode_example`` for
them) turns ``test_reproduces_E16`` red; skipping the prefix check turns
``test_a_template_that_rewrites_earlier_turns_refuses`` red.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from core.errors import Refusal
from tests.support.enh018 import RewritingTok, Tok, ids_of
from tests.unit.test_sft_encoding_byte_identity import through_loss
from training.objectives.tokenize import IGNORE_INDEX
from training.signals.base import ColumnBinding, SupervisedExample

TWO_TURNS = (
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "a?"},
    {"role": "assistant", "content": "b."},
    {"role": "user", "content": "c?"},
    {"role": "assistant", "content": "d."},
)
RENDERED = "<|system|>be brief\n<|user|>a?\n<|assistant|>b.\n<|user|>c?\n<|assistant|>d.\n"


def encode_messages(tokenizer: Any, messages: Any, **kwargs: Any) -> tuple[list[int], list[int]]:
    # Imported per call so the reproduction is red on its assertion, not on collection,
    # at the commit before the function existed.
    from training.objectives import tokenize

    return tokenize.encode_messages(tokenizer, messages, **kwargs)  # type: ignore[no-any-return]


def _expected_labels() -> list[int]:
    ids = ids_of(RENDERED)
    labels = [IGNORE_INDEX] * len(ids)
    for answer in ("b.\n", "d.\n"):
        start = RENDERED.index("<|assistant|>" + answer) + len("<|assistant|>")
        for t in range(start, start + len(answer)):
            labels[t] = ids[t]
    return labels


def _chat_example(messages: tuple[dict[str, str], ...] = TWO_TURNS) -> SupervisedExample:
    return SupervisedExample(prompt_id="p", prompt="", completion=RENDERED, messages=messages)


def test_reproduces_E16(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the loss: exactly the two assistant spans are labelled, nothing else."""
    ids, labels = through_loss(monkeypatch, _chat_example(), "completion_only")
    assert ids == ids_of(RENDERED)
    assert labels == _expected_labels()
    kept = "".join(chr(ids[t]) for t, label in enumerate(labels) if label != IGNORE_INDEX)
    assert kept == "b.\nd.\n"


def test_encode_messages_labels_the_assistant_spans() -> None:
    ids, labels = encode_messages(Tok(), TWO_TURNS, policy="completion_only")
    assert (ids, labels) == (ids_of(RENDERED), _expected_labels())


def test_whole_sequence_labels_every_position() -> None:
    ids, labels = encode_messages(Tok(), TWO_TURNS, policy="whole_sequence")
    assert ids == labels == ids_of(RENDERED)


def test_a_template_that_rewrites_earlier_turns_refuses() -> None:
    with pytest.raises(Refusal) as caught:
        encode_messages(RewritingTok(), TWO_TURNS, policy="completion_only", row="p-7")
    assert caught.value.code == "template_not_prefix_stable"
    assert "p-7" in str(caught.value)


def test_whole_sequence_does_not_depend_on_the_template_being_prefix_stable() -> None:
    """``whole_sequence`` needs no spans, so it stays byte-identical to the encoding before
    ENH-018 (the rendered row, encoded once) even for a template the span check refuses."""
    tokenizer = RewritingTok()
    rendered = tokenizer.apply_chat_template(list(TWO_TURNS), tokenize=False)
    ids, labels = encode_messages(tokenizer, TWO_TURNS, policy="whole_sequence")
    assert ids == labels == ids_of(rendered)


def test_no_assistant_turn_refuses_under_completion_only() -> None:
    with pytest.raises(Refusal) as caught:
        encode_messages(Tok(), ({"role": "user", "content": "hello"},), policy="completion_only")
    assert caught.value.code == "example_no_assistant_turn"


def test_an_unknown_policy_is_refused() -> None:
    with pytest.raises(Refusal) as caught:
        encode_messages(Tok(), TWO_TURNS, policy="assistant_and_user")
    assert caught.value.code == "sft_masking_policy_unknown"


def test_the_corpus_keeps_messages_and_the_template_digest() -> None:
    """The wiring the loss dispatches on: ``corpus._example`` keeps ``messages`` (a tuple)
    and the template digest on the example; a text row carries ``messages=None``."""
    from training.signals.corpus import CorpusSource

    def source(roles: dict[str, tuple[str, str]]) -> Any:
        made = object.__new__(CorpusSource)
        made.resolved = SimpleNamespace(parts=[SimpleNamespace(binding=ColumnBinding(roles=roles))])
        made.context = SimpleNamespace(tokenizer=Tok())
        return made

    chat, template = source({"messages": ("conv", "messages")})._example(
        "p-1", {"conv": [dict(m) for m in TWO_TURNS]}
    )
    assert chat.messages == TWO_TURNS
    assert template is not None and chat.chat_template == template
    text, none = source({"text": ("body", "text")})._example("p-2", {"body": "hi"})
    assert text.messages is None and text.chat_template is None and none is None


def test_a_real_chat_template_is_prefix_stable_and_labels_only_the_answer() -> None:
    """One real Hugging Face tokenizer from the local cache, offline. Skipped when absent."""
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", local_files_only=True
        )
    except OSError:
        pytest.skip("no cached tiny-Qwen2 tokenizer on this machine")
    messages = TWO_TURNS[1:]
    ids, labels = encode_messages(tokenizer, messages, policy="completion_only")
    kept = tokenizer.decode(
        [i for i, label in zip(ids, labels, strict=True) if label != IGNORE_INDEX]
    )
    assert "b." in kept and "d." in kept
    assert "a?" not in kept and "c?" not in kept
