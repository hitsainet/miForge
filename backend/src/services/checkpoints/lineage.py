"""The parent chain, walked through manifests on disk  (FR-005.39, E-11).

**Manifests, never the index.** ADR-004 gives the index no authority over a correctness
answer, and a lineage chain is one: it is what R-02.23's *"lineage remains traceable across
runs"* means in practice, and it has to be the same answer on a machine the checkpoints
were merely copied to.

## ``truncated`` is not ``root``

Three terminations, and two of them look alike from a distance:

* ``root`` - ``parent`` is ``null``. *This is the beginning.*
* ``truncated`` - ``parent`` names something that no longer resolves on disk. *The record
  stops here.* The branch still **proceeds** (lineage is a chain of names, not of live
  files), but the response says where the chain ran out.
* ``limit`` - the walk was bounded.

Conflating the first two makes a partial tree look complete, which is the quietly wrong
answer ADR-013 forbids. They are two different facts and the response carries which one.

**R-02.29's tree is F9's.** This supplies the checkpoint edge and nothing about adapters,
and it ships **no depth value**: depth is a property of a walk, so F9 computes it from the
chain. The mockup's own handoff notes that its indentation came from a ``depth`` field and
that the real tree needs the walk.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from core.errors import Refusal
from models.domain_state import ArtifactKind, classify_domain, render_domain
from services.checkpoints import manifest as manifest_module
from services.checkpoints.paths import checkpoint_dir, parse_qualified_name

__all__ = ["Lineage", "LineageNode", "walk"]

#: Bounded by default. A chain is one file read per hop and a cycle is representable - a
#: manifest copied in from elsewhere can name a parent that names it back - so the walk is
#: finite by construction rather than by trusting the data.
DEFAULT_LIMIT = 256


@dataclass(frozen=True)
class LineageNode:
    """One checkpoint in a chain, with what a tree row shows.

    ``domain`` may be ``null`` and the node carries ``domain_state`` beside it, so a
    renderer can say *"no domain"* rather than leaving a blank that reads like missing data
    (ADR-012). ``test`` is the whole ``ScoreRecord`` because **every number names its scale
    and sample**: a score without its ``n`` and its set is not a measurement.
    """

    name: str
    run_id: str
    step: int
    domain: str | None
    domain_state: str
    domain_display: str
    parent: str | None
    base_model: str
    test: dict[str, Any] | None
    #: The second ancestor edge: a merged checkpoint descends from its base via ``parent``
    #: **and** from the adapter baked into it via this (R-02.45). Two ancestors, two fields.
    merged_adapter: dict[str, Any] | None
    #: Feature 026: the fold id when this checkpoint is a fold (its ``applied_patch`` says so).
    fold_id: str | None = None
    #: From the manifest (ADR-004). The boundary below compares it with the parent's.
    weights_sha256: str | None = None
    #: The checkpoint's directory, so :func:`services.stale_lens.tokenizer_digest` (028
    #: FR-028.25) is computed only for a node whose weights equal its parent's, as the tree
    #: does (review 028-2: hashing every node's tokenizer files was wasted work). Not served.
    directory: Path | None = None
    #: The stale-lens boundary (024 FR-024.6): ``True``, ``False`` or ``None`` (not compared),
    #: why, and one sentence. Computed by :func:`services.stale_lens.boundary`, the rule the
    #: tree also calls.
    stale_lens_boundary: bool | None = None
    stale_lens_reason: str = "not_compared"
    stale_lens_sentence: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "run_id": self.run_id,
            "step": self.step,
            "domain": self.domain,
            "domain_state": self.domain_state,
            "domain_display": self.domain_display,
            "parent": self.parent,
            "base_model": self.base_model,
            "test": self.test,
            "merged_adapter": self.merged_adapter,
            "weights_sha256": self.weights_sha256,
            "stale_lens_boundary": self.stale_lens_boundary,
            "stale_lens_reason": self.stale_lens_reason,
            "stale_lens_sentence": self.stale_lens_sentence,
        }


@dataclass(frozen=True)
class Lineage:
    """A chain from a checkpoint towards its root, and **how it ended**."""

    nodes: list[LineageNode] = field(default_factory=list)
    #: ``root`` | ``truncated`` | ``limit``. Never collapsed into a boolean.
    terminated: str = "root"
    #: The name the chain stopped at, for ``truncated``. ``None`` otherwise.
    terminated_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.as_dict() for n in self.nodes],
            "terminated": self.terminated,
            "terminated_at": self.terminated_at,
        }


def _node(doc: dict[str, Any], directory: Path) -> LineageNode:

    classification = classify_domain(doc, kind=ArtifactKind.CHECKPOINT)
    return LineageNode(
        name=str(doc["name"]),
        run_id=str(doc["run_id"]),
        step=int(doc["step"]),
        domain=classification.value,
        domain_state=classification.state.value,
        domain_display=render_domain(classification.value, classification.state),
        parent=doc.get("parent"),
        base_model=str(doc["base_model"]),
        test=doc.get("test"),
        merged_adapter=doc.get("merged_adapter"),
        fold_id=_fold_id_of(doc),
        weights_sha256=doc.get("weights_sha256"),
        directory=directory,
    )


def _fold_id_of(doc: dict[str, Any]) -> str | None:
    from services.reindex import fold_id_of

    return fold_id_of(doc)


def _with_boundaries(lineage: Lineage) -> Lineage:
    """Mark each node's stale-lens boundary against the next node, its parent (FR-024.6).

    The parent's hash is known one hop later, so this is a second pass. The last node is
    compared with nothing: a ``root`` is ruled by its step (PD-024-3); a ``truncated`` or
    ``limit`` chain did not reach the parent and reads ``not_compared``.
    """
    from services import stale_lens

    def digest(n: LineageNode | None) -> str | None:
        return (
            None if n is None or n.directory is None else stale_lens.tokenizer_digest(n.directory)
        )

    nodes = lineage.nodes
    marked: list[LineageNode] = []
    for index, node in enumerate(nodes):
        parent_node = nodes[index + 1] if index + 1 < len(nodes) else None
        same = (
            parent_node is not None
            and node.weights_sha256 is not None
            and node.weights_sha256 == parent_node.weights_sha256
        )
        value, reason, sentence = stale_lens.boundary(
            kind="checkpoint",
            step=node.step,
            parent=node.parent,
            own_hash=node.weights_sha256,
            parent_hash=parent_node.weights_sha256 if parent_node is not None else None,
            merged=node.merged_adapter is not None,
            folded=node.fold_id is not None,
            base_model=node.base_model,
            parent_reached=parent_node is not None,
            own_tokenizer=digest(node) if same else None,
            parent_tokenizer=digest(parent_node) if same else None,
        )
        marked.append(
            replace(
                node,
                stale_lens_boundary=value,
                stale_lens_reason=reason,
                stale_lens_sentence=sentence,
            )
        )
    return replace(lineage, nodes=marked)


def walk(
    run_id: str,
    step: int,
    *,
    root: Path | None = None,
    limit: int = DEFAULT_LIMIT,
) -> Lineage:
    """Follow ``parent`` by **name** from ``(run_id, step)`` until the chain ends.

    Raises:
        Refusal: ``checkpoint_not_found`` or ``checkpoint_manifest_invalid`` for the
            **starting** checkpoint only. A broken link further up is a ``truncated``
            chain, not a failure: the thing asked about exists and the honest answer is the
            part of its history that survives.
    """
    start_dir = checkpoint_dir(run_id, step, root=root)
    doc = manifest_module.read(start_dir)
    nodes = [_node(doc, start_dir)]
    seen = {nodes[0].name}

    while True:
        parent = nodes[-1].parent
        if parent is None:
            return _with_boundaries(Lineage(nodes=nodes, terminated="root"))
        if len(nodes) >= limit:
            return _with_boundaries(Lineage(nodes=nodes, terminated="limit", terminated_at=parent))
        if parent in seen:
            # A cycle is reachable through copied-in manifests. Reported as the chain
            # stopping at a name rather than as the root, for the same reason as a missing
            # one: it is not the beginning, and saying so would be a false tree.
            return _with_boundaries(
                Lineage(nodes=nodes, terminated="truncated", terminated_at=parent)
            )

        parsed = parse_qualified_name(parent)
        if parsed is None:
            return _with_boundaries(
                Lineage(nodes=nodes, terminated="truncated", terminated_at=parent)
            )
        _, parent_run, parent_step = parsed
        try:
            parent_dir = checkpoint_dir(parent_run, parent_step, root=root)
            parent_doc = manifest_module.read(parent_dir)
        except Refusal:
            # The name no longer resolves on disk - the checkpoint was deleted, or this tree
            # was copied without its ancestors (E-11). The chain is TRUNCATED at that name.
            return _with_boundaries(
                Lineage(nodes=nodes, terminated="truncated", terminated_at=parent)
            )

        node = _node(parent_doc, parent_dir)
        if node.name != parent:
            # The directory exists but holds a different checkpoint. Treated as the record
            # stopping rather than as a hop, because following it would attribute an
            # ancestry the manifest does not claim.
            return _with_boundaries(
                Lineage(nodes=nodes, terminated="truncated", terminated_at=parent)
            )
        nodes.append(node)
        seen.add(node.name)
