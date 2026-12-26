"""Preparing a run's watchlist before the loop starts  (feature 027, FR-027.1, FR-027.2, PD-027-1).

Called once by :func:`training.run_driver.drive_recorded_run` for a definition with a
``watchlist`` block. Pins the watchlist through :mod:`services.watchlist_source` (the one
``resolve`` call per run start) and resolves the sample part's prompts through F4's own slot
loader, so the sample is read the way a test set is. The prompts are handed to the trainer and
written nowhere.
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa

from core.errors import refuse
from services import watchlist_source
from training.watchlist.wiring import WatchlistSetup


def prepare(definition: Any, *, session: Any, transport: Any = None) -> WatchlistSetup | None:
    """The run's :class:`WatchlistSetup`, or ``None`` when it has no watchlist block."""
    block = definition.watchlist
    if block is None:
        return None
    every = (
        definition.cadences.test_every
        if block.cadence == "test"
        else definition.cadences.retention_every
    )
    sample = block.sample.model_dump(mode="json")
    outcome = watchlist_source.pin(block, transport=transport)
    if isinstance(outcome, watchlist_source.NotPinned):
        return WatchlistSetup(sample=sample, every=int(every), refused=outcome)
    # Review R1 #7: the concept is checked again against what was PINNED, before step 1. The
    # validation read may be older than this one, or may not have been checked at all.
    from training.stop.watchlist_limit import NAME as WATCHLIST_LIMIT

    limit = definition.enabled_conditions().get(WATCHLIST_LIMIT)
    if limit is not None:
        watchlist_source.assert_concept_known(
            outcome.concepts, limit.get("concept"), watchlist=block.watchlist
        )
    return WatchlistSetup(
        sample=sample,
        every=int(every),
        pinned=outcome,
        prompts=sample_prompts(session, block.sample),
    )


def sample_prompts(session: Any, sample: Any) -> list[str]:
    """Every prompt of the sample's part (and split), in file order. The draw happens in the
    trainer."""
    from services.parts.tables import CONTRACT_PARTS
    from services.scoring import sets
    from services.scoring.entrypoint import load_slot

    local_path = session.execute(
        sa.select(CONTRACT_PARTS.c.local_path).where(CONTRACT_PARTS.c.id == sample.part_id)
    ).scalar_one_or_none()
    if local_path is None:
        raise refuse(
            "watchlist_sample_unresolvable",
            f"The watchlist sample names part {sample.part_id!r}, which is not imported here. "
            f"Import it, then define the run again.",
            part_id=sample.part_id,
        )
    from services.run_definition import evaluation_slot_for_part

    # The same slot a test set becomes, provenance included: load_slot records the set's
    # identity and refuses a slot without one (evaluation_set_unresolvable).
    slot = {**evaluation_slot_for_part(session, sample.part_id), "split": sample.split}
    rows, _markers, _reference = load_slot(slot)
    # F4's own row reader, so the prompt column is found exactly as a test set's is.
    return [sets._prompt_from(row, index).text for index, row in enumerate(rows)]


__all__ = ["prepare", "sample_prompts"]
