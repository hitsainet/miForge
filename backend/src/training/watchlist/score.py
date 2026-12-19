"""The watchlist score, computed in the trainer  (feature 027, FR-027.4; FTDD Q-T3, PD-027-7).

Pure functions over tensors: residuals, lens matrices and unembedding rows in, per-position and
per-window concept scores out. No model, no I/O, no module state, so the hand-computed test and
the cross-implementation parity test (FR-027.10) both run these exact lines.

**The definitions are a closed, versioned registry** (:data:`DEFINITIONS`, IC-4). A watchlist
names its definition by id; an id this registry does not hold refuses at run start
(``watchlist_definition_unknown``) rather than falling back to the nearest one, because two
definitions that differ by a sign or a norm give numbers that look alike and mean different
things. The ids must equal the vendored handoff contract's ``x-scoring-definitions`` keys;
:func:`assert_matches_contract` checks that at pin time and a unit test pins it.

``jlens.concept_minus_mean_control_logit/1``, in the contract's own words: per position ``t``
and watched layer ``L`` (a 0-based block index), the lens logit of a token is
``w_u[first_piece] . (J_L h_L[t])`` in float32, with **no final norm** and **no unembedding
bias**; ``score[t, c]`` is the mean over layers of the concept's logit minus the mean control
logit. The aggregation over a window's positions is the watchlist's own (``mean`` or ``max``).

The unembedding is the run's **current** one (PD-027-2): the score is what serving these
weights with the old lens mounted would report, which is why every score carries
``lens_fresh`` (FR-027.6).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from core.errors import refuse

REFERENCE_DEFINITION_ID = "jlens.concept_minus_mean_control_logit/1"

#: A window's score from its positions' scores. Applied as the watchlist carries it.
AGGREGATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "mean": lambda s: s.mean(0),
    "max": lambda s: s.amax(0),
}


@dataclass(frozen=True)
class Definition:
    """One scoring definition: its id, whether it subtracts the control mean, and its norm rule."""

    definition_id: str
    uses_controls: bool
    final_norm: bool
    unembedding_bias: str


#: THE REGISTRY. Closed: a definition arrives here by a decision and a version bump, never by a
#: lookup that tolerates unknown ids.
DEFINITIONS: dict[str, Definition] = {
    REFERENCE_DEFINITION_ID: Definition(
        definition_id=REFERENCE_DEFINITION_ID,
        uses_controls=True,
        final_norm=False,
        unembedding_bias="excluded",
    ),
}


def definition(definition_id: str) -> Definition:
    """The registered definition, or refuse ``watchlist_definition_unknown`` naming the known
    ids."""
    found = DEFINITIONS.get(definition_id)
    if found is None:
        raise refuse(
            "watchlist_definition_unknown",
            f"The watchlist names the scoring definition {definition_id!r}, which miForge's "
            f"scorer does not implement. Known: {sorted(DEFINITIONS)}. A score computed by a "
            f"different definition would look like this one and mean something else, so the "
            f"run does not start with it.",
            definition_id=definition_id,
            known=sorted(DEFINITIONS),
        )
    return found


def assert_matches_contract(contract: Mapping[str, Any]) -> None:
    """Refuse when the registry and the handoff contract's definitions disagree (IC-4).

    ``contract`` is the parsed handoff schema. Its ``x-scoring-definitions`` keys are the ids
    the producer may write; its ``x-scoring-definition-terms`` state the norm and bias rules.
    """
    ids = set((contract.get("x-scoring-definitions") or {}).keys())
    if ids != set(DEFINITIONS):
        raise refuse(
            "watchlist_definition_registry_drift",
            f"The vendored handoff contract defines {sorted(ids)} and miForge's scorer "
            f"implements {sorted(DEFINITIONS)}. Re-vendor the contract and implement the new "
            f"definition before scoring with it.",
            contract=sorted(ids),
            implemented=sorted(DEFINITIONS),
        )
    terms = contract.get("x-scoring-definition-terms") or {}
    for definition_id, spec in DEFINITIONS.items():
        stated = terms.get(definition_id) or {}
        if bool(stated.get("final_norm", False)) != spec.final_norm or (
            stated.get("unembedding_bias", spec.unembedding_bias) != spec.unembedding_bias
        ):
            raise refuse(
                "watchlist_definition_registry_drift",
                f"The contract states {stated} for {definition_id!r}; miForge implements "
                f"final_norm={spec.final_norm}, unembedding_bias={spec.unembedding_bias!r}.",
                definition_id=definition_id,
            )


def unembedding_rows(
    w_u: torch.Tensor,
    concept_token_ids: Sequence[Sequence[int]],
    control_token_ids: Sequence[Sequence[int]] = (),
) -> torch.Tensor:
    """``[n_concepts + n_controls, d_model]`` float32: the FIRST piece of each token's ids."""
    ids = [int(t[0]) for t in concept_token_ids] + [int(t[0]) for t in control_token_ids]
    index = torch.tensor(ids, dtype=torch.long, device=w_u.device)
    return w_u.index_select(0, index).float()


def layer_logits(j_mat: torch.Tensor, h: torch.Tensor, w_rows: torch.Tensor) -> torch.Tensor:
    """``[T, n_rows]`` float32 lens logits at one layer: ``w_rows . (j_mat @ h)``, no norm, no bias.

    ``h`` is ``[T, d_model]``, ``j_mat`` the layer's ``[d_model, d_model]`` lens matrix.
    """
    y = h.to(j_mat.dtype) @ j_mat.T
    return y.float() @ w_rows.float().T


def position_scores(
    z_by_layer: Sequence[torch.Tensor], n_concepts: int, *, uses_controls: bool = True
) -> torch.Tensor:
    """``[T, n_concepts]``: per layer, concept logit minus the mean control logit; mean over
    layers."""
    per = []
    for z in z_by_layer:
        concepts = z[:, :n_concepts]
        if uses_controls:
            concepts = concepts - z[:, n_concepts:].mean(-1, keepdim=True)
        per.append(concepts)
    return torch.stack(per).mean(0)


def window_score(scores: torch.Tensor, mask: Any, aggregation: str) -> torch.Tensor | None:
    """``[n_concepts]``: the aggregation over the masked positions; ``None`` when none is
    selected."""
    if aggregation not in AGGREGATIONS:
        raise refuse(
            "watchlist_aggregation_unknown",
            f"Window aggregation {aggregation!r} is not one of {sorted(AGGREGATIONS)}.",
            aggregation=aggregation,
        )
    index = torch.as_tensor(mask, dtype=torch.bool).cpu().nonzero(as_tuple=True)[0]
    if index.numel() == 0:
        return None
    return AGGREGATIONS[aggregation](scores.index_select(0, index.to(scores.device)))


def score_residuals(
    *,
    residuals: Mapping[int, torch.Tensor],
    lens: Mapping[int, torch.Tensor],
    w_rows: torch.Tensor,
    n_concepts: int,
    spec: Definition,
) -> torch.Tensor:
    """``[T, n_concepts]`` per-position scores for one prompt, from its residuals at the lens
    layers."""
    z_by_layer = [layer_logits(lens[layer], residuals[layer], w_rows) for layer in sorted(lens)]
    return position_scores(z_by_layer, n_concepts, uses_controls=spec.uses_controls)


def score_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Score one golden-activation case of ``jlens-handoff-cases.json`` (FR-027.10).

    The case carries residuals, lens matrices and the unembedding rows of every piece id it
    names; the token rule picks each token's first piece, as on the live path.
    """
    spec = definition(str(case["definition_id"]))
    piece_ids = sorted(int(t) for t in case["unembedding_rows"])
    compact = torch.tensor(
        [case["unembedding_rows"][str(t)] for t in piece_ids], dtype=torch.float32
    )
    where = {t: i for i, t in enumerate(piece_ids)}
    concepts = [[where[int(t)] for t in ids] for ids in case["concept_token_ids"]]
    controls = [[where[int(t)] for t in ids] for ids in (case.get("control_token_ids") or [])]
    w_rows = unembedding_rows(compact, concepts, controls if spec.uses_controls else ())
    layers = [int(layer) for layer in case["layers"]]
    scores = score_residuals(
        residuals={
            layer: torch.tensor(case["residuals"][str(layer)], dtype=torch.float32)
            for layer in layers
        },
        lens={
            layer: torch.tensor(case["lens"][str(layer)], dtype=torch.float32) for layer in layers
        },
        w_rows=w_rows,
        n_concepts=len(concepts),
        spec=spec,
    )
    windows = {
        name: window_score(scores, mask, str(case["window_aggregation"]))
        for name, mask in case["window_masks"].items()
    }
    return {"per_position": scores, "windows": windows}


__all__ = [
    "AGGREGATIONS",
    "DEFINITIONS",
    "REFERENCE_DEFINITION_ID",
    "Definition",
    "assert_matches_contract",
    "definition",
    "layer_logits",
    "position_scores",
    "score_case",
    "score_residuals",
    "unembedding_rows",
    "window_score",
]
