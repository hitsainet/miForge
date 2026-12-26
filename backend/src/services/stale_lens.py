"""The stale-lens boundary: where in a lineage a lens stops describing the weights  (FR-024.6).

A lens (a J-Lens, Jacobian lens) is fitted on one exact parameter set. Every node of a
checkpoint's lineage and of the artifact tree says whether its weights differ from its
parent's - a **stale-lens boundary** - with a reason from a closed set and one sentence in
the suite's result language.

**One rule, two callers.** :func:`boundary` is called by both
:func:`services.checkpoints.lineage.walk` (which reads manifests) and
:func:`services.tree.compose` (which reads the index), so the two answers cannot disagree by
construction of the rule; FR-024.7's test pins that their *inputs* agree.

The rule, in order (FTDD §6.2):

1. an adapter is always a boundary (``adapter_applied``);
2. a root (``parent`` null) at step >= 1 was trained from its base (``trained_from_base``);
   a step-0 root is ``not_compared``, because nothing on disk proves its bytes equal the
   base's (PD-024-3);
3. a node whose parent was not reached (a truncated chain, an off-index parent) is
   ``not_compared``;
4. a weights hash that differs from the parent's is a boundary: ``merged`` when the node
   carries a ``merged_adapter``, else ``trained``;
5. an equal hash with a different tokenizer digest is a boundary (``tokenizer_changed``,
   028 FR-028.25): a lens is read through token ids, so the same weights under another
   tokenizer are not the parameter set the lens was fitted on;
6. an equal hash where either tokenizer digest is missing is ``not_compared``;
7. an equal hash and an equal tokenizer digest is not a boundary (``identical``).

**Hashes, never names** (M6): two saves of identical bytes under different names are one
parameter set, and two different parameter sets can never share a hash.

miForge **never** clears, writes or relabels a lens's own state (BR-004): this module only
says where a boundary lies in miForge's own history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from core.canonical import sha256_of, sha256_of_file

__all__ = ["REASONS", "SENTENCES", "TOKENIZER_FILES", "Boundary", "boundary", "tokenizer_digest"]

Reason = Literal[
    "trained",
    "merged",
    "folded",
    "adapter_applied",
    "trained_from_base",
    "tokenizer_changed",
    "identical",
    "not_compared",
]

#: The closed set of reasons, in the FPRD's order.
REASONS: tuple[Reason, ...] = (
    "trained",
    "merged",
    "folded",
    "adapter_applied",
    "trained_from_base",
    "tokenizer_changed",
    "identical",
    "not_compared",
)

#: The files that make up a tokenizer's identity (028 FR-028.25), as ``save_pretrained``
#: writes them at a checkpoint's root.
TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
)

#: One sentence per reason; ``{parent}`` and ``{base_model}`` are filled in. The frontend
#: renders the server's sentence: there is no second copy of these words (IC-2).
SENTENCES: dict[str, str] = {
    "trained": "Lenses fitted on {parent} are stale here: these weights were trained from it.",
    "merged": (
        "Lenses fitted on {parent} are stale here: an adapter was merged into these weights."
    ),
    "folded": (
        "Lenses fitted on {parent} are stale here: a J-Lens intervention was folded into these "
        "weights."
    ),
    "adapter_applied": (
        "Lenses fitted on {parent} are stale here: this adapter changes the served weights."
    ),
    "trained_from_base": (
        "Lenses fitted on {base_model} are stale here: these weights were trained from it."
    ),
    "tokenizer_changed": (
        "Lenses fitted on {parent} are stale here: the weights are the same but the tokenizer "
        "differs."
    ),
    "identical": "Same weights as {parent}: a lens fitted there still describes these.",
    "not_compared": (
        "Not compared: miForge cannot prove these weights equal or differ from {parent}."
    ),
}

#: ``(stale_lens_boundary, stale_lens_reason, stale_lens_sentence)``.
Boundary = tuple[bool | None, str, str]


def boundary(
    *,
    kind: str,
    step: int,
    parent: str | None,
    own_hash: str | None,
    parent_hash: str | None,
    merged: bool,
    base_model: str | None,
    folded: bool = False,
    parent_reached: bool = True,
    own_tokenizer: str | None = None,
    parent_tokenizer: str | None = None,
) -> Boundary:
    """Whether this node is a stale-lens boundary, why, and the sentence that says so.

    Args:
        kind: ``checkpoint`` or ``adapter``.
        step: the node's step.
        parent: the parent's name (an adapter's base), or ``None`` for a root.
        own_hash: the node's ``weights_sha256``.
        parent_hash: the parent's ``weights_sha256``, or ``None`` when it was not read.
        merged: the node carries a ``merged_adapter``.
        folded: the node is a fold (feature 026: its manifest's ``applied_patch`` is a fold's).
        base_model: the root model the node descends from, for the root sentence.
        parent_reached: ``False`` when a walk stopped at this node's parent (truncated).
        own_tokenizer: the node's :func:`tokenizer_digest`, or ``None`` when it has none.
        parent_tokenizer: the parent's :func:`tokenizer_digest`, or ``None``.
    """
    label = parent if parent else (base_model or "the base model")
    if kind == "adapter":
        return _say(True, "adapter_applied", parent=label, base_model=base_model)
    if parent is None:
        if step >= 1:
            return _say(True, "trained_from_base", parent=label, base_model=base_model)
        return _say(None, "not_compared", parent=label, base_model=base_model)
    if not parent_reached or parent_hash is None or own_hash is None:
        return _say(None, "not_compared", parent=label, base_model=base_model)
    if own_hash != parent_hash:
        reason = "folded" if folded else ("merged" if merged else "trained")
        return _say(True, reason, parent=label, base_model=base_model)
    if own_tokenizer is None or parent_tokenizer is None:
        return _say(None, "not_compared", parent=label, base_model=base_model)
    if own_tokenizer != parent_tokenizer:
        return _say(True, "tokenizer_changed", parent=label, base_model=base_model)
    return _say(False, "identical", parent=label, base_model=base_model)


def _say(value: bool | None, reason: str, *, parent: str, base_model: str | None) -> Boundary:
    sentence = SENTENCES[reason].format(parent=parent, base_model=base_model or "the base model")
    return value, reason, sentence


def tokenizer_digest(directory: Path) -> str | None:
    """sha256 over the canonical ``[[name, sha256(bytes)], ...]`` of the tokenizer files present.

    Files are taken from :data:`TOKENIZER_FILES` and sorted by name. A directory holding none
    of them (or none at all) has no digest: ``None``, never a hash of nothing.
    """
    entries: list[list[str]] = []
    for name in sorted(TOKENIZER_FILES):
        path = directory / name
        try:
            if not path.is_file():
                continue
            entries.append([name, sha256_of_file(path)])
        except OSError:
            continue
    if not entries:
        return None
    return sha256_of(entries)
