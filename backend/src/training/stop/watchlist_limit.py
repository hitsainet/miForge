"""``watchlist_limit``: stop when a watchlist concept's score crosses a bound  (027 FR-027.7).

The sixth stop condition (D43), registered with the other five, ranked after the retention
floor (PD-027-3): like the floor, it is a limit on harm.

Fires when the last ``consecutive_boundaries`` **cadenced** scores for ``concept`` are all
beyond ``bound`` in ``direction`` (``above``: score > bound; ``below``: score < bound). Reads
``mf_watchlist_scores`` only, and only rows with ``out_of_cadence`` false: an operator's ad-hoc
check must not stop the run it was checking (as F6 decided for ``mf_scores``).

The verdict names the scores it read, their steps and whether each was read through a lens
fitted on these weights (``lens_fresh``): after the first optimizer step it never is, and a
stop reason must not read as a calibrated detector result.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import sqlalchemy as sa

from core.errors import refuse
from training.stop.base import StopContext, StopReason, Verdict, config_value

NAME = StopReason.WATCHLIST_LIMIT.value
DIRECTIONS = ("above", "below")
#: Its parameters, in the order a refusal names them; served by GET /stop-conditions so the form
#: and forge_list_stop_conditions ask for each (none is defaulted).
REQUIRED_PARAMETERS = ("concept", "bound", "direction", "consecutive_boundaries")


def _config(config: Mapping[str, Any]) -> tuple[int | str, float, str, int]:
    concept = config_value(
        config,
        "concept",
        condition=NAME,
        constraint="It names a concept of the run's watchlist: its token or its concept_index.",
    )
    raw_bound = config_value(
        config,
        "bound",
        condition=NAME,
        constraint="It is the score beyond which the run stops, on the watchlist's own scale.",
    )
    direction = config_value(
        config, "direction", condition=NAME, constraint="It is 'above' or 'below'."
    )
    raw_count = config_value(
        config,
        "consecutive_boundaries",
        condition=NAME,
        constraint="It is how many cadenced boundaries in a row must cross the bound, at least 1.",
    )
    try:
        bound = float(raw_bound)
        count = int(raw_count)
    except (TypeError, ValueError) as exc:
        raise refuse(
            "stop_condition_config_incomplete",
            f"{NAME!r} needs a numeric 'bound' and an integer 'consecutive_boundaries'.",
            condition=NAME,
        ) from exc
    if direction not in DIRECTIONS:
        raise refuse(
            "stop_condition_config_incomplete",
            f"{NAME!r} direction must be one of {list(DIRECTIONS)}; got {direction!r}.",
            condition=NAME,
            parameter="direction",
        )
    if count < 1 or isinstance(raw_count, bool):
        raise refuse(
            "stop_condition_config_incomplete",
            f"{NAME!r} consecutive_boundaries must be at least 1; got {raw_count!r}.",
            condition=NAME,
            parameter="consecutive_boundaries",
        )
    if not isinstance(concept, (int, str)) or isinstance(concept, bool) or concept == "":
        raise refuse(
            "stop_condition_config_incomplete",
            f"{NAME!r} concept must be a concept's token or its concept_index.",
            condition=NAME,
            parameter="concept",
        )
    return concept, bound, str(direction), count


def cadenced_rows(
    session: Any, run_id: str, concept: int | str, limit: int
) -> list[dict[str, Any]]:
    """The newest ``limit`` cadenced rows for ``concept``, newest first.

    Out-of-cadence rows are excluded, and so is the step-0 baseline: it scores the weights before
    any training, so it is no boundary of the run and must not count toward
    ``consecutive_boundaries`` (027 review R1 #1).
    """
    from training.watchlist.tables import WATCHLIST_SCORES as T

    column = T.c.concept_index if isinstance(concept, int) else T.c.concept
    rows = session.execute(
        sa.select(T)
        .where(
            T.c.run_id == run_id,
            column == concept,
            T.c.out_of_cadence.is_(False),
            T.c.step > 0,
        )
        .order_by(T.c.step.desc(), T.c.created_at.desc())
    ).mappings()
    newest: dict[int, dict[str, Any]] = {}
    for row in rows:
        # A re-score of one step appends; the newest row of a step is the one that counts.
        newest.setdefault(int(row["step"]), dict(row))
        if len(newest) == limit:
            break
    return list(newest.values())


class WatchlistLimit:
    """The sixth condition (027)."""

    SUMMARY = (
        "Stops when a watchlist concept's score stays beyond a bound for a number of "
        "evaluation boundaries in a row. Scores after the first step are read through a lens "
        "fitted on the starting weights."
    )
    name = NAME

    def evaluate(self, ctx: StopContext, config: Mapping[str, Any]) -> Verdict:
        concept, bound, direction, count = _config(config)
        rows = [] if ctx.session is None else cadenced_rows(ctx.session, ctx.run_id, concept, count)
        if len(rows) < count:
            return Verdict(
                condition=NAME,
                triggered=False,
                observed_at_step=int(rows[0]["step"]) if rows else ctx.step,
                detail=(
                    f"{len(rows)} of {count} cadenced watchlist scores recorded for "
                    f"{concept!r}; bound {direction} {bound:.4f}"
                ),
                values={"concept": concept, "bound": bound, "direction": direction, "scores": []},
            )

        def beyond(score: float) -> bool:
            return score > bound if direction == "above" else score < bound

        crossed = all(beyond(float(row["score"])) for row in rows)
        newest = rows[0]
        fresh = all(bool(row["lens_fresh"]) for row in rows)
        lens_note = "" if fresh else "; read through the lens fitted on the starting weights"
        return Verdict(
            condition=NAME,
            triggered=crossed,
            observed_at_step=int(newest["step"]),
            detail=(
                f"watchlist {newest['concept']!r} {float(newest['score']):.4f} "
                f"({newest['scale']}, n={int(newest['n'])}) at step {int(newest['step'])}; "
                f"{count} cadenced boundar{'y' if count == 1 else 'ies'} "
                f"{'all' if crossed else 'not all'} {direction} {bound:.4f}{lens_note}"
            ),
            values={
                "concept": concept,
                "bound": bound,
                "direction": direction,
                "scores": [
                    {
                        "step": int(row["step"]),
                        "score": float(row["score"]),
                        "lens_fresh": bool(row["lens_fresh"]),
                    }
                    for row in rows
                ],
            },
        )


CONDITION = WatchlistLimit()

__all__ = ["CONDITION", "NAME", "WatchlistLimit", "cadenced_rows"]
